"""Serve headless LIBERO simulators over HTTP using one process per session."""

import argparse
import asyncio
import base64
import io
import multiprocessing
import os
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from scipy.spatial.transform import Rotation

from examples.robot.libero.protocol import (
    CONTROL_HZ,
    RENDER_SIDE,
    TOOL_NAME,
    VLM_JPEG_QUALITY,
    validate_target,
    vlm_image_size,
)

# Select CPU-only headless rendering before importing MuJoCo.
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from robosuite import macros

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def camera_rgb(image):
    """Return one camera frame in the orientation expected by the agent."""
    return np.ascontiguousarray(np.asarray(image)[::-1, ::-1].astype(np.uint8))


def jpeg_data_url(rgb_image):
    """Encode a full-field, aspect-preserving JPEG for the VLM."""
    image = Image.fromarray(rgb_image)
    size = vlm_image_size(*image.size)
    if image.size != size:
        image = image.resize(size, resample=Image.Resampling.BILINEAR)
    jpeg_buffer = io.BytesIO()
    image.save(jpeg_buffer, format="JPEG", quality=VLM_JPEG_QUALITY)
    base64_jpeg = base64.b64encode(jpeg_buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + base64_jpeg


def pose_matrix(position, rotation):
    pose = np.eye(4)
    pose[:3, :3] = np.reshape(rotation, (3, 3))
    pose[:3, 3] = position
    return pose


def pose_fields(pose):
    xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return pose[:3, 3].tolist(), np.roll(xyzw, 1).tolist()


class PandaGeometry:
    def __init__(self, environment, observation, image_convention):
        self.sim = environment.sim
        self.robot = environment.robots[0]
        root = self.robot.robot_model.root_body
        self.world_from_base = pose_matrix(self.sim.data.get_body_xpos(root), self.sim.data.get_body_xmat(root))
        self.base_from_world = np.linalg.inv(self.world_from_base)

        model, data = self.sim.model, self.sim.data
        grip_from_world = np.linalg.inv(self.world_from_grip())
        cameras = {}
        for name, parent, parent_from_world in (
            ("agentview", "robot_base", self.base_from_world),
            ("robot0_eye_in_hand", "grip_site", grip_from_world),
        ):
            index = model.camera_name2id(name)
            height, width = observation[name + "_image"].shape[:2]
            jpeg_width, jpeg_height = vlm_image_size(width, height)
            focal = 0.5 * height / np.tan(np.deg2rad(model.cam_fovy[index]) / 2)
            # Optical axes are right/down/forward. camera_rgb flips both raw axes;
            # robosuite's OpenGL observations already count rows from the bottom.
            fx = -focal * jpeg_width / width
            fy = {"opengl": focal, "opencv": -focal}[image_convention] * jpeg_height / height
            gl_from_optical = np.diag([1, -1, -1, 1])
            world_from_gl = pose_matrix(data.cam_xpos[index], data.cam_xmat[index])
            position, quat = pose_fields(parent_from_world @ world_from_gl @ gl_from_optical)
            cameras[name] = {
                "size_wh": [jpeg_width, jpeg_height],
                "jpeg_K": [[fx, 0, (jpeg_width - 1) / 2], [0, fy, (jpeg_height - 1) / 2], [0, 0, 1]],
                "parent": parent, "position_m": position, "quaternion_wxyz": quat,
            }

        pads = {}
        for side, joint in zip(("left", "right"), self.robot.gripper.joints):
            name = self.robot.gripper.important_geoms[side + "_fingerpad"][0]
            joint_id = model.joint_name2id(joint)
            axis = grip_from_world[:3, :3] @ data.xaxis[joint_id]
            center = (grip_from_world @ np.append(data.get_geom_xpos(name), 1))[:3]
            zero_center = center - axis * float(data.get_joint_qpos(joint))
            pads[side] = {"center_at_zero_m": zero_center.tolist(), "axis_per_positive_qpos": axis.tolist()}
        self.calibration = {"cameras": cameras, "pads_in_grip_site": pads}

    def world_from_grip(self):
        site = self.robot.eef_site_id
        return pose_matrix(self.sim.data.site_xpos[site], self.sim.data.site_xmat[site])

    def measured_pose(self):
        position, quat = pose_fields(self.base_from_world @ self.world_from_grip())
        return {"ee_position_m": position, "ee_quaternion_wxyz": quat}


class LiberoSimulator:
    """Own one LIBERO episode and its optional video."""

    def __init__(
        self, *, suite, task_id, init_state_id, seed, max_control_steps, video_path,
    ):
        if max_control_steps < 1:
            raise ValueError("max_control_steps must be at least 1")
        # Evaluation uses a fixed initial state; training uses a random seed.
        if (init_state_id is None) == (seed is None):
            raise ValueError("Provide init_state_id for evaluation or seed for training")

        task_suite = benchmark.get_benchmark_dict()[suite]()
        if not 0 <= task_id < task_suite.n_tasks:
            raise ValueError(f"task_id out of range: {task_id}")

        task = task_suite.get_task(task_id)
        initial_state = None
        if init_state_id is not None:
            initial_states = task_suite.get_task_init_states(task_id)
            if not 0 <= init_state_id < len(initial_states):
                raise ValueError(f"init_state_id out of range: {init_state_id}")
            initial_state = initial_states[init_state_id]

        bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        # Apply the session budget below instead of robosuite's horizon.
        environment = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file),
            camera_heights=RENDER_SIDE,
            camera_widths=RENDER_SIDE,
            control_freq=CONTROL_HZ,
            ignore_done=True,
        )
        try:
            environment.seed(7 if seed is None else seed)
            observation = environment.reset()
            if initial_state is not None:
                observation = environment.set_init_state(initial_state)
            # Let the robot settle before returning the first observation.
            for _ in range(10):
                observation, _, _, _ = environment.step([0.0] * 6 + [-1.0])
            environment.sim.forward()
            self.geometry = PandaGeometry(environment, observation, macros.IMAGE_CONVENTION)
            self.calibration = self.geometry.calibration
        except BaseException:
            environment.close()
            raise

        self.environment = environment
        self.observation = observation
        self.task_description = task.language
        self.task_completed = environment.check_success()
        self.control_steps = 0
        self.max_control_steps = max_control_steps
        self.video_path = Path(video_path) if video_path else None
        self.video_frames = [camera_rgb(observation["agentview_image"])] if video_path else []

    def observe(self):
        """Return only the task state needed by the agent."""
        # Sample images and proprioception at the same boundary without advancing physics.
        self.environment.sim.forward()
        self.observation = self.environment.env._get_observations(force_update=True)
        return {
            "success": bool(self.task_completed),
            "control_steps": self.control_steps,
            "step_limit": self.max_control_steps,
            **self.geometry.measured_pose(),
            "finger_qpos_m": np.asarray(self.observation["robot0_gripper_qpos"]).tolist(),
            "agentview_image": jpeg_data_url(camera_rgb(self.observation["agentview_image"])),
            "wrist_image": jpeg_data_url(camera_rgb(self.observation["robot0_eye_in_hand_image"])),
        }

    def execute_eef_target(self, **arguments):
        """Track a fixed absolute target for up to the requested number of steps."""
        self.environment.sim.forward()
        try:
            quat = validate_target(arguments, self.geometry.measured_pose())
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError(str(error)) from None
        target = arguments["target"]
        rotation = Rotation.from_quat(np.roll(quat, -1))
        world_target = self.geometry.world_from_base @ pose_matrix(target["position"], rotation.as_matrix())
        for _ in range(arguments["steps"]):
            if self.task_completed or self.control_steps >= self.max_control_steps:
                break
            self.environment.sim.forward()
            current = self.geometry.world_from_grip()
            translation = world_target[:3, 3] - current[:3, 3]
            rotation = Rotation.from_matrix(world_target[:3, :3] @ current[:3, :3].T).as_rotvec()
            error = np.concatenate((translation, rotation))
            # Invert robosuite OSC's per-axis scale_action using the loaded controller limits.
            ctrl = self.geometry.robot.controller
            fraction = np.clip((error - ctrl.output_min) / (ctrl.output_max - ctrl.output_min), 0, 1)
            command = ctrl.input_min + fraction * (ctrl.input_max - ctrl.input_min)
            command = np.append(command, 1.0 if target["gripper_closed"] else -1.0)
            self.observation = self.environment.step(command)[0]
            self.control_steps += 1
            self.task_completed = self.environment.check_success()
            if self.video_path:
                self.video_frames.append(camera_rgb(self.observation["agentview_image"]))

    def inspect_task_state(self):
        """Return privileged geometric state used only during training."""
        base_environment = self.environment.env
        goal = base_environment.parsed_problem["goal_state"][0]
        target_position = base_environment.object_states_dict[goal[1]].get_geom_state()["pos"]
        gripper_position = np.asarray(self.observation["robot0_eef_pos"])
        target_xy = target_position[:2] - gripper_position[:2]

        target = base_environment.objects_dict.get(goal[1])
        left_contact = right_contact = both_fingerpads_contact = None
        if target is not None:
            gripper = base_environment.robots[0].gripper
            left_contact = base_environment.check_contact(
                gripper.important_geoms["left_fingerpad"], target.contact_geoms
            )
            right_contact = base_environment.check_contact(
                gripper.important_geoms["right_fingerpad"], target.contact_geoms
            )
            both_fingerpads_contact = base_environment._check_grasp(gripper, target)

        goal_xy = None
        if len(goal) == 3:
            goal_position = base_environment.object_states_dict[goal[2]].get_geom_state()["pos"]
            goal_xy = goal_position[:2] - target_position[:2]

        return {
            "target_body_origin_xy_relative_to_eef_m": np.round(target_xy, 4).tolist(),
            "eef_height_above_target_body_origin_m": round(float(gripper_position[2] - target_position[2]), 4),
            "left_fingerpad_contacts_target": left_contact,
            "right_fingerpad_contacts_target": right_contact,
            "both_fingerpads_contact_target": both_fingerpads_contact,
            "goal_body_origin_xy_relative_to_target_body_origin_m": np.round(goal_xy, 4).tolist() if goal_xy is not None else None,
        }

    def close(self):
        """Save the video, when enabled, and release MuJoCo resources."""
        try:
            if self.video_path and self.video_frames:
                self.video_path.parent.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(str(self.video_path), self.video_frames, fps=CONTROL_HZ)
        finally:
            self.environment.close()


def run_simulator(connection, config):
    """Run one simulator session in an isolated process."""
    simulator = None
    try:
        simulator = LiberoSimulator(**config)

        while True:
            operation, params = connection.recv()
            if operation == "init":
                connection.send((True, {
                    "task": simulator.task_description,
                    "calibration": simulator.calibration,
                }))
            elif operation == "close":
                simulator.close()
                simulator = None
                connection.send((True, None))
                break
            else:
                try:
                    if operation == "observe":
                        result = simulator.observe()
                    elif operation == TOOL_NAME:
                        result = simulator.execute_eef_target(**params)
                    elif operation == "inspect_task_state":
                        result = simulator.inspect_task_state()
                    else:
                        raise ValueError(f"Unknown simulator operation: {operation}")
                    connection.send((True, result))
                except Exception as error:
                    traceback.print_exc()
                    connection.send((False, {"type": type(error).__name__, "message": str(error)}))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        traceback.print_exc()
        try:
            connection.send((False, {"type": type(error).__name__, "message": str(error)}))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        if simulator is not None:
            simulator.close()
        connection.close()


class SimulatorProcess:
    """Communicate with one isolated simulator process."""

    def __init__(self, context, config):
        self.connection, child_connection = context.Pipe()
        try:
            self.process = context.Process(target=run_simulator, args=(child_connection, config))
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child_connection.close()
        self.lock = asyncio.Lock()

    async def call(self, operation, params):
        async with self.lock:
            return await asyncio.get_running_loop().run_in_executor(None, self._request, operation, params)

    def _request(self, operation, params):
        try:
            self.connection.send((operation, params))
            success, result = self.connection.recv()
        except (EOFError, BrokenPipeError):
            self.process.join()
            raise RuntimeError(f"Simulator process exited with code {self.process.exitcode}") from None

        if not success:
            if result["type"] == "ValueError":
                raise ValueError(result["message"])
            raise RuntimeError(f"{result['type']}: {result['message']}")
        return result

    async def close(self):
        await self.call("close", {})



@asynccontextmanager
async def lifespan(app):
    app.state.sessions = {}
    app.state.session_slots = asyncio.Semaphore(app.state.max_sessions)
    app.state.process_context = multiprocessing.get_context("spawn")
    try:
        yield
    finally:
        simulators = list(app.state.sessions.values())
        app.state.sessions.clear()
        results = await asyncio.gather(*(simulator.close() for simulator in simulators), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result


app = FastAPI(lifespan=lifespan)


def get_session(session_id):
    simulator = app.state.sessions.get(session_id)
    if simulator is None:
        raise ValueError(f"Unknown simulator session: {session_id}")
    return simulator


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/sessions/{session_id}/new")
async def new(session_id: str, params: dict):
    if session_id in app.state.sessions:
        raise ValueError(f"Simulator session already exists: {session_id}")

    # The slot stays taken until the session closes or creation fails.
    await app.state.session_slots.acquire()
    try:
        if session_id in app.state.sessions:
            raise ValueError(f"Simulator session already exists: {session_id}")

        video_path = None
        if app.state.video_dir is not None:
            initial_state = f"init{params['init_state_id']}" if params["init_state_id"] is not None else f"seed{params['seed']}"
            video_path = app.state.video_dir / f"{params['suite']}_task{params['task_id']}_{initial_state}_{session_id}.mp4"

        simulator = SimulatorProcess(app.state.process_context, {**params, "video_path": video_path})
        try:
            app.state.sessions[session_id] = simulator
            # The child sends its task description and calibration once it is ready.
            return await simulator.call("init", None)
        except BaseException:
            app.state.sessions.pop(session_id, None)
            simulator.connection.close()
            if simulator.process.is_alive():
                simulator.process.terminate()
            await asyncio.get_running_loop().run_in_executor(None, simulator.process.join)
            raise
    except BaseException:
        app.state.session_slots.release()
        raise


@app.post("/sessions/{session_id}/observe")
async def observe(session_id: str):
    return await get_session(session_id).call("observe", {})


@app.post("/sessions/{session_id}/execute_eef_target")
async def execute_eef_target(session_id: str, params: dict):
    return await get_session(session_id).call(TOOL_NAME, params)


@app.post("/sessions/{session_id}/inspect_task_state")
async def inspect_task_state(session_id: str):
    return await get_session(session_id).call("inspect_task_state", {})


@app.post("/sessions/{session_id}/close")
async def close(session_id: str):
    simulator = get_session(session_id)
    app.state.sessions.pop(session_id)
    try:
        await simulator.close()
    finally:
        app.state.session_slots.release()


@app.exception_handler(Exception)
async def handle_error(_, error: Exception):
    traceback.print_exception(type(error), error, error.__traceback__)
    return JSONResponse(status_code=500, content={"error": {"type": type(error).__name__, "message": str(error)}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--max-sessions", type=int, default=128)
    parser.add_argument("--video-dir", type=Path)
    args = parser.parse_args()
    if args.max_sessions < 1:
        parser.error("--max-sessions must be at least 1")
    app.state.max_sessions = args.max_sessions
    app.state.video_dir = args.video_dir.resolve() if args.video_dir else None
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
