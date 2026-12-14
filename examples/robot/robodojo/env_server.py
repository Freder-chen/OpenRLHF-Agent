"""RoboDojo HTTP sessions and dual-X5 control, with Isaac isolated in a worker."""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import io
import json
import math
import multiprocessing
import os
import re
import sys
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from scipy.spatial.transform import Rotation

from .protocol import (
    ARMS,
    CAMERAS,
    CONTROL_HZ,
    MAX_ROTATION_RAD,
    MAX_TRANSLATION_M,
    TOOL_NAME,
    validate_target,
)

PHYSICS_DT = 0.004
PHYSICS_STEPS_PER_CONTROL = round(1 / (CONTROL_HZ * PHYSICS_DT))
INITIAL_CAMERA_WARMUP_FRAMES = 24

COMPLETION_CONDITIONS = {
    "organize_table": [
        "All four requested object placements and orientations must hold simultaneously, with the objects stationary.",
        "Both arms must return to their initial end-effector positions and orientations.",
    ],
    "classify_objects_by_language": [
        "Every object must be inside the basket assigned to its category in task_description, below the basket rim.",
        "Both arms must return to their initial end-effector positions and orientations.",
    ],
}


def pose_transform(pose):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(np.asarray(pose)[[4, 5, 6, 3]]).as_matrix()
    transform[:3, 3] = pose[:3]
    return transform


def forward_kinematics(chain, joint_positions):
    """Return the base-to-link6 transform for the X5's serial revolute joints."""
    transform = np.eye(4)
    for joint_index, (origin, axis) in enumerate(chain):
        motion = np.eye(4)
        motion[:3, :3] = Rotation.from_rotvec(axis * joint_positions[joint_index]).as_matrix()
        transform = transform @ origin @ motion
    return transform


class RoboDojoSimulator:
    def __init__(self):
        self.env = None
        self.termination_reason = None
        self.control_steps = 0
        self.execution = {"status": "idle", "executed_control_steps": 0}
        self.video_path = None
        self._log = None
        self._video_writer = None

    def initialize(self, application, episode: dict, options: dict, session_id: str) -> dict:
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
        from env.observation_manager.obs_manager import ObsManager
        from env.seed_manager.seed_manager import SeedManager
        from omegaconf import OmegaConf
        from task.RoboDojo import task_registry
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        task_name = episode["task_name"]
        self.completion_conditions = list(COMPLETION_CONDITIONS.get(task_name, ()))
        layout_index = episode["layout_index"]

        config_dir = Path(ENV_CONFIG_PATH)
        evaluation = load_yaml(config_dir / "arx_x5.yml")
        evaluation.update(task_name=task_name, seed=episode["layout_seed"], num_envs=1, device_id=0)
        config = OmegaConf.create({
            **{
                name: load_yaml(config_dir / name / f"{evaluation['config'][name]}.yml")
                for name in ("sim", "scene", "camera", "robot")
            },
            "task_env": load_yaml(Path(ROOT_DIR) / "task" / BENCHMARK / "config" / f"{task_name}.yml"),
            "eval_cfg": evaluation,
        })
        config = process_randomization(config)
        config, _ = process_config(config, task_name=task_name)
        config.sim.scene.num_envs = 1
        config.sim.seed = [layout_index]
        config.camera.default_frequency = CONTROL_HZ
        if float(config.sim.dt) != PHYSICS_DT or int(config.sim.decimation) != 1:
            raise ValueError(f"This adapter requires native dt={PHYSICS_DT} and decimation=1")
        if evaluation["observation"]["collect_freq"] != CONTROL_HZ:
            raise ValueError(f"This adapter requires native observation frequency {CONTROL_HZ} Hz")
        if any(config.task_env.get(name) for name in ("Garment", "Fluid", "Deformable", "SoftBody")):
            raise ValueError("Only rigid-body tasks are supported")
        for robot in config.robot.robots:
            robot.need_planner = False
        seeds = SeedManager(config.eval_cfg)
        seeds.init_eval()
        layout = seeds.get_seed_scene_info(layout_index)

        class SessionTask(task_registry.load_task_class(task_name)[1]):
            def _post_setup_scene(task, sim):
                super()._post_setup_scene(sim)
                task.obs_manager.initialize(task)

        self.env = SessionTask(config, application)
        environment = self.env
        environment.success = [True]
        environment.end_flag = [False]
        environment.take_action_cnt = [0]
        environment.obs_manager = ObsManager(
            obs_config=config.eval_cfg.observation, num_envs=1, dt=PHYSICS_DT,
            task_name=task_name, description_cfg=config.eval_cfg.get("description", {}),
            seeds_per_env=[layout_index],
        )
        layout_manager = environment.scene_manager.layout_manager
        layout_manager.replay = True
        layout_manager.set_saved_layout(0, layout)
        environment.reset(seed=[layout_index])
        environment.obs_manager.reset()
        environment.scene_manager.apply_saved_poses(env_idx_list=[0])
        if not layout_manager.layout_valid[0]:
            raise RuntimeError(f"Invalid saved layout: {episode}")
        stable, unstable = layout_manager.check_layout_stability(environment)
        if not stable or unstable or not environment.success[0]:
            raise RuntimeError(f"Saved layout is unstable: {unstable}")
        for _ in range(200):
            environment.sim_step()
        environment.robot_manager.set_origin_endpose()
        environment.robot_manager.set_robot_init_state()
        environment.reward_manager.init_state()
        environment.run_reward()
        self.robots = {
            side: environment.robot_manager.get_robot_by_arm_name(f"{side}_arm") for side in ARMS
        }

        # Control uses each arm's own URDF kinematics instead of RoboDojo's planner.
        self.kinematic_chains = {}
        for side, robot in self.robots.items():
            urdf = ElementTree.parse(robot.urdf_path).getroot()
            chain = []
            for joint_name in robot.arm_joints_name:
                joint = urdf.find(f"joint[@name='{joint_name}']")
                origin = joint.find("origin")
                transform = np.eye(4)
                transform[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.attrib["rpy"], sep=" ")
                ).as_matrix()
                axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
                chain.append((transform, axis))
            self.kinematic_chains[side] = chain
        self.initial_poses = self._poses()

        logs, videos = [], []
        if options["log_dir"]:
            directory = Path(options["log_dir"])
            directory.mkdir(parents=True, exist_ok=True)
            logs = [str((directory / f"{session_id}.actions.jsonl").resolve())]
            self._log = open(logs[0], "a", buffering=1)
            self._write_log({"event": "initialized", "config": episode, "initial_ee_pose": self.initial_poses})
        if options["video_dir"]:
            self.video_path = Path(options["video_dir"]) / f"{task_name}_{session_id}.mp4"
            videos = [str(self.video_path.resolve())]

        # Cameras return stale frames until the USD stage loads and a few renders run.
        from isaacsim.core.utils.stage import is_stage_loading

        while is_stage_loading():
            self.env.render()
        for _ in range(INITIAL_CAMERA_WARMUP_FRAMES):
            self.env.obs_manager.render_for_capture()
        self._capture_observation()
        if self.video_path is not None:
            self._record_video()

        observation = self.observe()

        import omni.usd
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        if not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0):
            raise ValueError("X5 calibration requires a stage in metres")
        origin = np.asarray(self.env.env_origins[0].cpu(), dtype=float)
        link6_from_environment = {
            side: np.linalg.inv(pose_transform(pose)) for side, pose in observation["ee_pose"].items()
        }
        cameras = {}
        camera_manager = self.env.camera_manager
        for name, side in zip(CAMERAS, (None, *ARMS)):
            camera = camera_manager.cameras[0][camera_manager.camera_names[0].index(name)]
            position, quaternion = [
                np.asarray(value.cpu() if hasattr(value, "cpu") else value, dtype=float)
                for value in camera.get_world_pose(camera_axes="ros")
            ]
            transform = pose_transform(np.concatenate([position - origin, quaternion]))
            if side is not None:
                transform = link6_from_environment[side] @ transform
            encoded_image = observation["images"][name].split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(encoded_image))) as picture:
                width, height = picture.size
            source_width, source_height = camera.get_resolution()
            intrinsics = np.asarray(camera.get_intrinsics_matrix(device="cpu"), dtype=float)
            intrinsics[:2] *= np.asarray([width / source_width, height / source_height])[:, None]
            cameras[name] = {
                "size_wh": [width, height], "jpeg_K": intrinsics.tolist(),
                "parent": "environment_origin" if side is None else f"{side}_link6",
                "position_m": transform[:3, 3].tolist(),
                "quaternion_wxyz": Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist(),
            }

        manager = self.env.robot_manager
        transforms = UsdGeom.XformCache()
        pads = {}
        for side, robot in self.robots.items():
            entity = manager.robot_key[manager.robot_list.index(robot)]
            pads[side] = {}
            for joint_name in robot.gripper_joints_name:
                joint_path = entity.root_physx_view.dof_paths[0][entity.joint_names.index(joint_name)]
                joint = UsdPhysics.PrismaticJoint.Get(stage, joint_path)
                finger = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
                joint_axis = Gf.Vec3d(*np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())])
                axis = np.asarray(Gf.Rotation(joint.GetLocalRot0Attr().Get()).TransformDir(joint_axis))
                finger_axis = np.asarray(Gf.Rotation(joint.GetLocalRot1Attr().Get()).TransformDir(joint_axis))
                vertices = []
                for collider in Usd.PrimRange(finger):
                    if not collider.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get():
                        continue
                    for prim in Usd.PrimRange(collider):
                        if prim.IsA(UsdGeom.Mesh):
                            mesh = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                            relative = np.asarray(transforms.ComputeRelativeTransform(prim, finger)[0]).T
                            vertices.append(mesh @ relative[:3, :3].T + relative[:3, 3])
                if not vertices:
                    raise ValueError(f"No collision mesh for {side}.{joint_name}")
                vertices = np.concatenate(vertices)
                distances = vertices @ finger_axis
                surface = vertices[np.isclose(distances, distances.min(), atol=1e-6, rtol=0)]
                if len(surface) < 3 or np.linalg.matrix_rank(surface - surface.mean(axis=0), tol=1e-6) != 2:
                    raise ValueError(f"No planar inner pad surface for {side}.{joint_name}")
                center = (surface.min(axis=0) + surface.max(axis=0)) / 2
                finger_pose = manager.get_link_pose(robot, finger.GetName(), env_idx_list=[0], is_relative=True)[0]
                link6_from_finger = link6_from_environment[side] @ pose_transform(finger_pose)
                center = link6_from_finger[:3, :3] @ center + link6_from_finger[:3, 3]
                pads[side][joint_name] = {
                    "center_at_zero_m": (center - axis * observation["finger_qpos_m"][side][joint_name]).tolist(),
                    "axis_per_positive_qpos": axis.tolist(),
                }
        calibration = {"cameras": cameras, "pads_in_link6": pads}

        return {**observation, "calibration": calibration, "logs": logs, "videos": videos}

    def observe(self) -> dict:
        images = {}
        for camera, frame in self.frames.items():
            picture = frame.copy()
            picture.thumbnail((512, 512), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            picture.save(buffer, format="JPEG", quality=85)
            images[camera] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        finger_qpos = {}
        for side, robot in self.robots.items():
            joints = self.env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0]
            finger_qpos[side] = dict(zip(robot.gripper_joints_name, map(float, joints)))
        return {
            "task_description": self.task_description,
            "completion_conditions": self.completion_conditions,
            "images": images,
            "ee_pose": self._poses(),
            "initial_ee_pose": self.initial_poses,
            "finger_qpos_m": finger_qpos,
            "control_steps": self.control_steps,
            "step_limit": self.env.step_lim,
            "action_execution": self.execution.copy(),
            "success": self.termination_reason == "success",
            "done": self.termination_reason is not None,
            "termination_reason": self.termination_reason,
        }

    def execute_eef_target(self, arguments: dict, request_id: str) -> dict:
        """Check both targets before moving, then track them until the hold or episode ends."""
        from env.robot_manager.control_manager import MetaControl

        self.execution = {
            "status": "running", "requested_control_steps": arguments["steps"],
            "executed_control_steps": 0, "error": None,
        }
        self._write_log({"event": "action_start", "request_id": request_id, "arguments": arguments})
        if self.termination_reason is not None:
            self._mark_rejected(request_id, "Session is already done")
            return self.observe()

        # Check every requested arm first, so a bad target never moves the other arm.
        targets = {side: pose_transform(pose) for side, pose in self._poses().items()}
        for side, current in targets.items():
            arm = arguments["target"].get(side)
            if arm is None:
                continue
            target = pose_transform(arm["position"] + arm["quaternion_wxyz"])
            rotation = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).magnitude()
            if math.dist(target[:3, 3], current[:3, 3]) > MAX_TRANSLATION_M + 1e-9 or rotation > MAX_ROTATION_RAD + 1e-9:
                self._mark_rejected(
                    request_id,
                    f"{side} target must be within {MAX_TRANSLATION_M} m and {MAX_ROTATION_RAD} rad of its measured pose",
                )
                return self.observe()
            targets[side] = target

        manager = self.env.robot_manager
        controls = manager.control_manager.prev_control[0].copy()
        for side, arm in arguments["target"].items():
            robot = self.robots[side]
            lower, upper = robot.gripper_scale
            opening = float(not arm["gripper_closed"])
            primary = lower + (upper - lower) * (opening if robot.gripper_move["sign"] == 1 else 1 - opening)
            _, multiplier, offset = robot.gripper_move["mimic"]
            controls[manager.process_name(robot.gripper_name)] = {
                "position": [primary, primary * multiplier + offset], "velocity": [0.0, 0.0],
            }

        # Each control step runs one bounded damped least-squares IK update per arm.
        translation_step_m = 0.02
        rotation_step_rad = 0.1
        joint_step_rad = 0.05
        damping = 0.05
        difference_step = 1e-5
        record_video = self.video_path is not None
        interpolated_steps = math.floor(PHYSICS_STEPS_PER_CONTROL * 0.8)
        for _ in range(arguments["steps"]):
            starts = {}
            for side, robot in self.robots.items():
                joints = np.asarray(manager.get_joint(robot, env_idx_list=[0])[0], dtype=float)
                root = pose_transform(manager.get_link_pose(robot, robot.base_link, env_idx_list=[0], is_relative=True)[0])
                chain = self.kinematic_chains[side]
                current = root @ forward_kinematics(chain, joints)
                measured = pose_transform(manager.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0])
                position_error = np.linalg.norm(current[:3, 3] - measured[:3, 3])
                rotation_error = Rotation.from_matrix(current[:3, :3] @ measured[:3, :3].T).magnitude()
                if not (position_error < 0.002 and rotation_error < 0.01):
                    raise RuntimeError(f"{side} robot FK does not match measured link6")
                translation = targets[side][:3, 3] - current[:3, 3]
                rotation = Rotation.from_matrix(targets[side][:3, :3] @ current[:3, :3].T).as_rotvec()
                translation *= min(1.0, translation_step_m / max(np.linalg.norm(translation), 1e-12))
                rotation *= min(1.0, rotation_step_rad / max(np.linalg.norm(rotation), 1e-12))
                jacobian = np.zeros((6, len(joints)))
                for joint_index in range(len(joints)):
                    shifted = joints.copy()
                    shifted[joint_index] += difference_step
                    shifted_pose = root @ forward_kinematics(chain, shifted)
                    jacobian[:3, joint_index] = (shifted_pose[:3, 3] - current[:3, 3]) / difference_step
                    jacobian[3:, joint_index] = Rotation.from_matrix(
                        shifted_pose[:3, :3] @ current[:3, :3].T
                    ).as_rotvec() / difference_step
                joint_delta = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + damping**2 * np.eye(6), np.concatenate([translation, rotation])
                )
                entity = manager.robot_key[manager.robot_list.index(robot)]
                limits = np.asarray(entity.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu(), dtype=float)
                lower = np.maximum(limits[:, 0], joints - joint_step_rad)
                upper = np.minimum(limits[:, 1], joints + joint_step_rad)
                if np.any(lower > upper):
                    raise RuntimeError(f"{side} joints are outside the bounded valid interval")
                joint_target = np.clip(joints + joint_delta, lower, upper).astype(np.float32).tolist()

                arm_name = manager.process_name(robot.arm_name)
                controls[arm_name] = {"position": joint_target, "velocity": [0.0] * len(joint_target)}
                starts[arm_name] = manager.get_joint(robot, env_idx_list=[0])[0].tolist()
                if side in arguments["target"]:
                    gripper_name = manager.process_name(robot.gripper_name)
                    starts[gripper_name] = manager.get_end_effector_real_val(robot, env_idx_list=[0])[0].tolist()
            for physics_step in range(PHYSICS_STEPS_PER_CONTROL):
                fraction = min(1.0, (physics_step + 1) / (interpolated_steps + 1))
                frame = controls.copy()
                for name, initial in starts.items():
                    frame[name] = {
                        **controls[name],
                        "position": [start + fraction * (end - start) for start, end in zip(initial, controls[name]["position"])],
                    }
                manager.control_robot(meta_control_list=[MetaControl(frame)])
                manager.control_manager.prev_control[0] = frame
                self.env.sim_step(render=False)
            self.control_steps += 1
            self.env.take_action_cnt[0] = self.control_steps
            self.execution["executed_control_steps"] += 1
            self.env.reward_manager.step(env_idx_list=[0])
            at_limit = self.control_steps >= self.env.step_lim
            reward = self.env.reward_manager.get_reward(final_check=at_limit or not self.env.success[0])[0]
            native_failed = not self.env.success[0]
            success = bool(not native_failed and reward > 1 - 1e-3)
            if success or at_limit or native_failed:
                if success:
                    self.termination_reason = "success"
                elif native_failed:
                    self.termination_reason = "task_failure"
                else:
                    self.termination_reason = "control_step_limit"
                self.env.end_flag[0] = True
                self.env.success[0] = success
            if record_video:
                self._capture_observation()
                self._record_video()
            if self.termination_reason is not None:
                break

        self.execution["status"] = "terminated" if self.termination_reason is not None else "completed"
        if not record_video:
            self._capture_observation()
        self._write_log({
            "event": "action_end", "request_id": request_id, "action_execution": self.execution,
            "success": self.termination_reason == "success", "done": self.termination_reason is not None,
            "termination_reason": self.termination_reason,
        })
        return self.observe()

    def _mark_rejected(self, request_id: str, error: str) -> None:
        self.execution.update(status="rejected", error=error)
        self._write_log({"event": "action_rejected", "request_id": request_id, **self.execution})

    def close(self) -> None:
        resources = self._video_writer, self._log, self.env
        self._video_writer = self._log = self.env = None
        errors = []
        for resource in resources:
            if resource is not None:
                try:
                    resource.close()
                except Exception as error:
                    errors.append(error)
        if errors:
            raise RuntimeError("; ".join(str(error) for error in errors))

    def _poses(self) -> dict:
        return {
            side: self.env.robot_manager.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0].tolist()
            for side, robot in self.robots.items()
        }

    def _capture_observation(self) -> None:
        self.env.obs_manager.render_for_capture()
        raw = self.env.obs_manager.get_obs(env_idx_list=[0])[0]
        self.task_description = str(raw["instruction"])
        self.frames = {camera: Image.fromarray(raw["vision"][camera]["color"]) for camera in CAMERAS}

    def _write_log(self, record: dict) -> None:
        if self._log is not None:
            self._log.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _record_video(self) -> None:
        from utils.save_file import VideoStreamWriter

        head, left, right = [self.frames[camera] for camera in CAMERAS]
        height = max(left.height, right.height)
        height += height % 2
        wrists = []
        for view in (left, right):
            width = max(2, round(view.width * height / view.height))
            width += width % 2
            wrists.append(np.asarray(view.resize((width, height), Image.Resampling.LANCZOS)))
        bottom = np.concatenate(wrists, axis=1)
        head_height = max(2, round(head.height * bottom.shape[1] / head.width))
        head_height += head_height % 2
        top = np.asarray(head.resize((bottom.shape[1], head_height), Image.Resampling.LANCZOS))
        frame = np.concatenate((top, bottom), axis=0)
        if self._video_writer is None:
            self._video_writer = VideoStreamWriter(str(self.video_path), *frame.shape, fps=CONTROL_HZ)
        self._video_writer.append(frame)


def worker_main(connection, options: dict, worker_id: str) -> None:
    application = simulator = log_file = None
    try:
        # Keep __pycache__ files out of the RoboDojo checkout.
        sys.dont_write_bytecode = True
        root = Path(options["robodojo_root"])
        if not (root / "env_cfg" / "arx_x5.yml").is_file():
            raise FileNotFoundError(f"Not a RoboDojo repository: {root}")
        if options["log_dir"]:
            directory = Path(options["log_dir"])
            directory.mkdir(parents=True, exist_ok=True)
            log_file = (directory / f"{worker_id}.worker.log").open("a", buffering=1)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log_file.fileno(), 1)
            os.dup2(log_file.fileno(), 2)
        sys.path.insert(0, str(root))
        device_id = options["device_id"]
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible_devices is not None:
            devices = visible_devices.split(",")
            if device_id >= len(devices) or not devices[device_id].strip():
                raise ValueError("device-id is outside CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = devices[device_id].strip()
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
        from env.camera_manager.capture.render_sync import zero_delay_kit_args
        from isaaclab.app import AppLauncher

        application = AppLauncher(
            headless=True, enable_cameras=True, device="cuda:0", multi_gpu=False,
            kit_args=zero_delay_kit_args(),
        ).app
        while True:
            command = connection.recv()
            method, params = command["method"], command["params"]
            if method == "shutdown":
                break
            if method == "new":
                session_id = params["session_id"]
                print(f"[session {session_id}] initializing {params['config']}", flush=True)
                simulator = RoboDojoSimulator()
                result = simulator.initialize(application, params["config"], options, session_id)
                if log_file is not None:
                    result["logs"].append(str(Path(log_file.name).resolve()))
            elif method == "close":
                simulator.close()
                simulator = None
                gc.collect()
                print(f"[session {session_id}] closed", flush=True)
                result = {"closed": True}
            else:
                result = simulator.execute_eef_target(params["arguments"], params["request_id"])
            connection.send({"result": result})
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as error:
        traceback.print_exc()
        try:
            connection.send({"error": {
                "type": type(error).__name__,
                "message": f"{error}. Session terminated; an interrupted action may have partially executed.",
            }})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        for resource in (simulator, application):
            if resource is not None:
                try:
                    resource.close()
                except BaseException:
                    traceback.print_exc()
        connection.close()
        if log_file is not None:
            log_file.close()


class IsaacWorker:
    """One persistent Isaac application; pipe operations run under the owning session's lock."""

    def __init__(self, options: dict):
        self.worker_id = uuid4().hex
        self.options = options
        self._stopping = False
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=worker_main, args=(child, options, self.worker_id))
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()

    def is_alive(self) -> bool:
        return not self._stopping and self.process.is_alive()

    def request(self, method: str, params: dict) -> dict:
        timeout = self.options["startup_timeout"] if method == "new" else self.options["request_timeout"]
        try:
            self.connection.send({"method": method, "params": params})
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self.connection.poll(min(0.2, max(0, deadline - time.monotonic()))):
                    return self.connection.recv()
                if not self.is_alive():
                    raise HTTPException(502, f"Worker exited with code {self.process.exitcode}; inspect its log")
        except (EOFError, BrokenPipeError, OSError) as error:
            raise HTTPException(502, f"Worker connection lost: {error}; session terminated") from error
        raise HTTPException(504, f"Worker {method} timed out after {timeout:g}s; session terminated")

    def stop(self, *, graceful: bool = False) -> None:
        if self._stopping:
            return
        self._stopping = True
        if graceful and self.process.is_alive():
            try:
                self.connection.send({"method": "shutdown", "params": {}})
                self.process.join(timeout=self.options["request_timeout"])
            except (EOFError, BrokenPipeError, OSError):
                pass
        self.connection.close()
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


class Session:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.worker = None
        self.lock = asyncio.Lock()
        self.ready = False
        self.has_slot = False


class SessionManager:
    """Create one Isaac worker per active session, bounded by --max-sessions."""

    def __init__(self, options: dict):
        self.options = options
        self.sessions = {}
        self.workers = set()
        self.max_sessions = options["max_sessions"]
        self.slots = asyncio.Semaphore(self.max_sessions)
        self.closing = False

    async def dispatch(self, session_id: str, method: str, params: dict) -> dict:
        if method not in ("new", "tool", "close"):
            raise HTTPException(404, f"Unknown method: {method}")
        if method == "new":
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
                raise ValueError("Invalid session_id")
            if set(params) != {"task_name", "layout_seed", "layout_index"}:
                raise ValueError("new requires exactly task_name, layout_seed and layout_index")
            task_name = params["task_name"]
            if not isinstance(task_name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", task_name):
                raise ValueError("task_name must be a RoboDojo task identifier")
            for name in ("layout_seed", "layout_index"):
                if type(params[name]) is not int or not 0 <= params[name] < 2**32:
                    raise ValueError(f"{name} must be an integer in [0, 2**32)")
            if self.closing:
                raise HTTPException(503, "Server is shutting down")
            if session_id in self.sessions:
                raise HTTPException(409, "Session is already active or starting")
            session = Session(session_id)
            self.sessions[session_id] = session
            await self.slots.acquire()
            session.has_slot = True
            try:
                session.worker = IsaacWorker(self.options)
                self.workers.add(session.worker)
            except BaseException:
                await self._abort(session)
                raise
            params = {"session_id": session_id, "config": params}
        elif method == "tool":
            if set(params) != {"name", "arguments", "request_id"} or params["name"] != TOOL_NAME:
                raise ValueError(f"tool requires name='{TOOL_NAME}', arguments and request_id")
            request_id = params["request_id"]
            if not isinstance(request_id, str) or not 1 <= len(request_id) <= 256:
                raise ValueError("request_id must be a nonempty string of at most 256 characters")
            params = {**params, "arguments": validate_target(params["arguments"])}
        elif params:
            raise ValueError(f"{method} takes no arguments")

        session = self.sessions.get(session_id)
        if session is None:
            if method == "close":
                return {"closed": True}
            raise HTTPException(404, "Unknown session")

        if method == "close" and session.worker is None:
            await self._abort(session)
            return {"closed": True}

        async with session.lock:
            if self.sessions.get(session_id) is not session:
                if method == "close":
                    return {"closed": True}
                raise HTTPException(404, "Unknown session")
            # A failed request leaves the worker in an unknown state, so stop it.
            try:
                pending = asyncio.create_task(asyncio.to_thread(session.worker.request, method, params))
                try:
                    reply = await asyncio.shield(pending)
                except asyncio.CancelledError:
                    await pending
                    raise
                if "error" in reply:
                    raise HTTPException(500, reply["error"])
            except BaseException:
                await self._abort(session)
                raise
            if method == "close":
                await self._abort(session)
            elif method == "new":
                session.ready = True
            return reply["result"]

    async def _abort(self, session: Session) -> None:
        """Stop the session's worker and release its slot, if still held."""

        worker, session.worker = session.worker, None
        session.ready = False
        self.sessions.pop(session.session_id, None)
        if worker is not None:
            self.workers.discard(worker)
            pending = asyncio.create_task(asyncio.to_thread(worker.stop))
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                await pending
                raise
        if session.has_slot:
            session.has_slot = False
            self.slots.release()


def create_app(options: dict) -> FastAPI:
    manager = SessionManager(options)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            manager.closing = True
            results = await asyncio.gather(
                *(manager.dispatch(session_id, "close", {}) for session_id in list(manager.sessions)),
                return_exceptions=True,
            )
            results += await asyncio.gather(
                *(asyncio.to_thread(worker.stop, graceful=True) for worker in list(manager.workers)),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    traceback.print_exception(result)

    app = FastAPI(lifespan=lifespan)
    app.state.manager = manager

    @app.get("/health")
    async def health():
        sessions = []
        for session in manager.sessions.values():
            worker = session.worker
            alive = worker is not None and worker.is_alive()
            sessions.append({
                "session_id": session.session_id, "worker_alive": alive, "ready": session.ready and alive,
                "worker_id": worker.worker_id if worker is not None else None,
            })
        return {
            "status": "ok", "active_sessions": sum(session.worker is not None for session in manager.sessions.values()),
            "max_sessions": manager.max_sessions,
            "workers": {
                "total": len(manager.workers),
                "starting": sum(session["worker_alive"] and not session["ready"] for session in sessions),
                "busy": sum(session["ready"] for session in sessions),
            },
            "sessions": sessions,
        }

    @app.get("/episodes")
    def evaluation_episodes():
        root = Path(options["robodojo_root"])
        config_dir = root / "task" / "RoboDojo" / "config"
        evaluation = yaml.safe_load((root / "env_cfg" / "arx_x5.yml").read_text(encoding="utf-8"))
        settings = yaml.safe_load((config_dir / "_task.yml").read_text(encoding="utf-8"))
        common = settings.get("common", {})
        layout_root = root / "Assets" / "Eval_Layout" / "RoboDojo" / evaluation["config_name"]
        layouts = {}
        for directory in layout_root.iterdir():
            if directory.is_dir() and re.fullmatch(r"0|[1-9][0-9]*", directory.name):
                layouts[int(directory.name)] = [path.name for path in directory.iterdir()]

        episodes, skipped_tasks = [], {}
        for path in sorted(config_dir.glob("*.yml")):
            if path.name.startswith("_"):
                continue
            task_name = path.stem
            task_config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if any(task_config.get(name) for name in ("Garment", "Fluid", "Deformable", "SoftBody")):
                skipped_tasks[task_name] = "Only rigid-body tasks are supported"
                continue
            task_settings = settings.get("tasks", {}).get(task_name, {})
            robot_config = task_settings.get("robot_config", common.get("robot_config", "dual_x5"))
            if robot_config == "dual_x5":
                robot_config = evaluation["config"]["robot"]
            robot_path = root / "env_cfg" / "robot" / f"{robot_config}.yml"
            robots = yaml.safe_load(robot_path.read_text(encoding="utf-8"))["robots"]
            if len(robots) != 2 or any(
                robot.get("robot_name") != "x5" or robot.get("robot_type") != "arm"
                or robot.get("coupled", False) or robot.get("type", "target") != "target"
                for robot in robots
            ):
                skipped_tasks[task_name] = "Task must use exactly two standard target X5 arms"
                continue
            count = int(task_settings.get("eval_nums", common.get("eval_nums", 50)))
            pattern = re.compile(rf"{re.escape(task_name)}_\d+\.json")
            for layout_seed, filenames in sorted(layouts.items()):
                available = sum(bool(pattern.fullmatch(filename)) for filename in filenames)
                if available < count:
                    raise HTTPException(503, f"{task_name}, seed {layout_seed}: requires {count} layouts, found {available}")
                episodes.extend(
                    {"task_name": task_name, "layout_seed": layout_seed, "layout_index": index}
                    for index in range(count)
                )
        return {
            "episodes": episodes,
            "skipped_tasks": skipped_tasks,
            "initial_camera_warmup_frames": INITIAL_CAMERA_WARMUP_FRAMES,
        }

    @app.post("/sessions/{session_id}/{method}")
    async def session_request(session_id: str, method: str, params: dict):
        return await manager.dispatch(session_id, method, params)

    @app.exception_handler(HTTPException)
    async def http_error(_, error):
        detail = error.detail if isinstance(error.detail, dict) else {"type": "HTTPError", "message": str(error.detail)}
        return JSONResponse(status_code=error.status_code, content={"error": detail})

    @app.exception_handler(ValueError)
    async def invalid_request(_, error):
        return JSONResponse(status_code=400, content={"error": {"type": "ValueError", "message": str(error)}})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--max-sessions", type=int, default=1)
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--video-dir", type=Path)
    args = parser.parse_args()
    if args.max_sessions < 1:
        parser.error("--max-sessions must be at least 1")
    if args.device_id < 0 or not 0 < args.startup_timeout < float("inf") or not 0 < args.request_timeout < float("inf"):
        parser.error("device-id must be nonnegative and timeouts must be finite and positive")
    options = {
        key: str(value.expanduser().resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    import uvicorn

    uvicorn.run(create_app(options), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
