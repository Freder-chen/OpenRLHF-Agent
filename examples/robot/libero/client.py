"""LIBERO HTTP client, task instructions, and agent environment."""

from __future__ import annotations

import json
from typing import Any

import httpx

from examples.robot.common import SessionClient
from openrlhf_agent.agentkit.environments import RobotEnvironment
from openrlhf_agent.types import Action, Message, ToolCall

from .protocol import (
    ACTION_TOOL,
    CONTROL_HZ,
    MAX_HOLD_STEPS,
    MAX_ROTATION_RAD,
    MAX_TRANSLATION_M,
    PRIVILEGED_FEEDBACK_TOOL,
    PRIVILEGED_TOOL_NAME,
    TOOL_NAME,
    validate_target,
)

CONTROL_STEP_LIMITS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

LIBERO_SYSTEM_PROMPT = f"""
Control a Franka Panda to complete the task within {{max_control_steps}} physical control steps.
Use synchronized external/wrist RGB and proprioception; recheck after motions and avoid unintended collisions.

FRAMES AND GEOMETRY
EEF poses locate grip_site in fixed robot-base metres (+x forward, +y left, +z up).
Unit wxyz quaternions rotate grip_site axes into the base; position axes stay fixed.
For each calibrated pad: center = center_at_zero_m + axis_per_positive_qpos * finger_qpos_m, in grip_site coordinates.
finger_qpos_m is ordered left, right; opening is measured joint separation in metres.
For a pad goal: position = desired_pad_position - R(quaternion) * center, using the intended orientation/opening.
Pad centers are geometric references, not contacts or grasp detectors.

Camera poses map optical axes (+X right, +Y down, +Z forward) into robot_base or grip_site.
For Z>0, [u,v,1] = jpeg_K * [X/Z,Y/Z,1]; (0,0) is the top-left pixel center.
Signed intrinsics include JPEG flips; do not flip again. Interpret wrist images with their synchronized EEF pose.
Pixels give rays, not depth; use both views and motion feedback.

ACTIONS AND TIMING
Call exactly one available tool per turn. Motion uses {TOOL_NAME}(target, steps, reason):
absolute position, quaternion_wxyz, gripper_closed (true closes, false opens), and a short reason.
Targets must be within {MAX_TRANSLATION_M} m and {MAX_ROTATION_RAD} rad of the latest measured pose.
Choose 1–{MAX_HOLD_STEPS} steps at {CONTROL_HZ} Hz ({1 / CONTROL_HZ:g} s/step; up to {MAX_HOLD_STEPS / CONTROL_HZ:g} s/call).
The controller tracks the same target throughout the hold, not a waypoint sequence or wait-until-reached command.
Choose shorter holds near contact/uncertainty, longer for predictable motion until the next visual replan.
Verify outcomes from measured pose, fingers and RGB, not commands.
Simulation pauses during inference. Invalid calls use one turn and zero control steps.
""".strip()


class LiberoClient(SessionClient):
    """Manage one LIBERO episode through a local HTTP simulator server."""

    def __init__(
        self,
        *,
        suite: str,
        task_id: int,
        init_state_id: int | None = None,
        seed: int | None = None,
        base_url: str,
        max_control_steps: int,
        privileged_feedback: bool = False,
    ) -> None:
        tools = [ACTION_TOOL]
        if privileged_feedback:
            tools.append(PRIVILEGED_FEEDBACK_TOOL)
        super().__init__(
            base_url=base_url,
            tools=tools,
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        self.config = {
            "suite": suite,
            "task_id": task_id,
            "init_state_id": init_state_id,
            "seed": seed,
            "max_control_steps": max_control_steps,
        }
        self.calibration: dict[str, Any] | None = None
        self.task_description: str | None = None
        self.privileged_feedback = privileged_feedback

    async def new(self) -> None:
        session = await self._request("new", self.config)
        self.task_description = session["task"]
        self.calibration = session["calibration"]
        self.observation = await self._request("observe", {})

    def context_messages(self) -> list[Message]:
        """Render the task and latest cached observation without simulator requests."""
        context = f"Task: {self.task_description}\nInstallation calibration: {json.dumps(self.calibration)}"
        content = [{"type": "text", "text": context}, *self.format_observation(self.observation)]
        return [Message(role="user", content=content)]

    async def execute_tool(self, call: ToolCall) -> str | list[dict[str, Any]]:
        arguments = call.arguments or {}
        if call.name == TOOL_NAME:
            await self._request(TOOL_NAME, arguments)
            self.observation = await self._request("observe", {})
            return self.format_observation(self.observation)

        # validate_action lets only privileged_feedback through otherwise.
        return json.dumps(await self._request("inspect_task_state", {}), ensure_ascii=False)

    async def _close_session(self) -> None:
        if self.task_description is not None:
            await self._request("close", {})

    def _raise_simulator_error(self, response: httpx.Response, payload: Any) -> None:
        error = payload["error"]
        if error["type"] == "ValueError":
            raise ValueError(error["message"])
        raise RuntimeError(error["message"])

    @staticmethod
    def format_observation(observation: dict[str, Any]) -> list[dict[str, Any]]:
        state = {
            name: observation[name]
            for name in ("ee_position_m", "ee_quaternion_wxyz", "finger_qpos_m", "control_steps")
        }
        return [
            {"type": "text", "text": json.dumps(state)},
            {"type": "text", "text": "\nAgent view:"},
            {"type": "image_url", "image_url": {"url": observation["agentview_image"]}},
            {"type": "text", "text": "\nWrist view:"},
            {"type": "image_url", "image_url": {"url": observation["wrist_image"]}},
        ]


class LiberoEnvironment(RobotEnvironment):
    """Validate one tool per turn, with optional training-only feedback."""

    client: LiberoClient

    def validate_action(self, action: Action) -> None:
        if action.error:
            raise ValueError(f"Invalid action response: {action.error}")
        calls = action.tool_calls or []
        if len(calls) != 1:
            raise ValueError("Each action turn must contain exactly one tool call")
        call = calls[0]
        if call.error:
            raise ValueError(call.error)
        if call.name == TOOL_NAME:
            validate_target(call.arguments or {}, self.client.observation)
        elif call.name == PRIVILEGED_TOOL_NAME and self.client.privileged_feedback:
            if call.arguments:
                raise ValueError("privileged_feedback takes no arguments")
        else:
            raise ValueError(f"Each action turn must contain one valid {TOOL_NAME} call")

    def should_stop(self) -> bool:
        observation = self.client.observation
        if observation is None:
            return False
        return self.client.success or observation["control_steps"] >= self.client.config["max_control_steps"]
