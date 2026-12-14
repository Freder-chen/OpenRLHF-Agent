"""RoboDojo HTTP client, task instructions, and agent environment."""

from __future__ import annotations

import json
from typing import Any

import httpx

from examples.robot.common import SessionClient
from openrlhf_agent.agentkit.environments import RobotEnvironment
from openrlhf_agent.types import Action, Message, ToolCall

from .protocol import (
    ACTION_TOOL,
    CAMERAS,
    CONTROL_HZ,
    MAX_HOLD_STEPS,
    MAX_ROTATION_RAD,
    MAX_TRANSLATION_M,
    TOOL_NAME,
)

ROBODOJO_SYSTEM_PROMPT = f"""
Control two ARX X5 arms to satisfy task_description and completion_conditions within step_limit physical control steps.
Use synchronized head/both-wrist RGB and proprioception; recheck after motions and avoid unintended collisions.

FRAMES AND GEOMETRY
EEF poses locate link6, not fingertips, in fixed environment-origin metres (+z up), not either robot base.
ee_pose/initial_ee_pose are [x,y,z,qw,qx,qy,qz]; unit wxyz quaternions rotate link6 axes into this frame.
Use initial_ee_pose for required returns.
pads_in_link6: center = center_at_zero_m + axis_per_positive_qpos * finger_qpos_m[arm][joint].
For a pad goal: position = desired_pad_position - R(quaternion) * center, using the intended orientation/opening.
joint7/joint8 positions are measured in metres.
Pad centers are nominal inner-surface references, not detected contacts.

Camera poses map optical axes (+X right, +Y down, +Z forward) into environment_origin, left_link6 or right_link6.
For Z>0, [u,v,1] = jpeg_K * [X/Z,Y/Z,1] in each JPEG, not the video mosaic.
SDK pixel coordinates span [0,width] x [0,height] from the top-left boundary, with principal point (width/2,height/2).
Interpret wrist images with their synchronized EEF poses; pixels give rays, not depth. Use all views and motion feedback.

ACTIONS AND TIMING
Call {TOOL_NAME}(target, steps, reason) exactly once per turn, with a short reason.
Supply target.left and/or target.right: absolute position, quaternion_wxyz and gripper_closed (true closes, false opens).
An omitted arm holds its measured pose at call start and prior gripper target. Gripper-only actions require measured arm poses.
Each target must be within {MAX_TRANSLATION_M} m and {MAX_ROTATION_RAD} rad of the latest measured pose; both are checked before any movement.
Both arms share 1–{MAX_HOLD_STEPS} steps at {CONTROL_HZ} Hz ({1 / CONTROL_HZ:g} s/step; up to {MAX_HOLD_STEPS / CONTROL_HZ:g} s/call), including gripper-only actions.
The controller tracks the same targets throughout the hold, not waypoint sequences or wait-until-reached commands.
Choose shorter holds near contact/uncertainty, longer for predictable motion until the next visual replan.
Verify outcomes from measured poses, fingers and RGB. Simulation pauses during inference.
Invalid calls use one turn and zero control steps.
""".strip()


class RoboDojoClient(SessionClient):
    """Manage one RoboDojo episode through a local HTTP simulator server."""

    def __init__(
        self,
        *,
        task_name: str,
        layout_seed: int,
        layout_index: int,
        base_url: str,
    ) -> None:
        super().__init__(base_url=base_url, tools=[ACTION_TOOL])
        self.config = {"task_name": task_name, "layout_seed": layout_seed, "layout_index": layout_index}
        self.calibration: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self._creation_attempted = False

    async def new(self) -> None:
        self._creation_attempted = True
        self.observation = await self._request("new", self.config)
        self.calibration = self.observation.pop("calibration")
        self.metadata = {key: self.observation.pop(key) for key in ("logs", "videos")}

    def context_messages(self) -> list[Message]:
        """Render cached state for reset or compaction without advancing simulation."""
        task = {
            key: self.observation[key]
            for key in ("task_description", "completion_conditions", "initial_ee_pose", "step_limit")
        }
        content = [
            {"type": "text", "text": json.dumps(task, ensure_ascii=False)},
            {"type": "text", "text": f"Installation calibration: {json.dumps(self.calibration)}"},
        ]
        content.extend(self.format_observation(self.observation))
        return [Message(role="user", content=content)]

    async def execute_tool(self, call: ToolCall) -> list[dict[str, Any]]:
        self.observation = await self._request("tool", {
            "name": call.name, "arguments": call.arguments, "request_id": call.call_id,
        })
        execution = self.observation["action_execution"]
        if execution["status"] == "rejected":
            raise ValueError(execution["error"])
        return self.format_observation(self.observation)

    async def _close_session(self) -> None:
        if not self._creation_attempted:
            return
        try:
            await self._request("close", {})
        except (httpx.HTTPError, RuntimeError):
            pass

    def _raise_simulator_error(self, response: httpx.Response, payload: Any) -> None:
        # FastAPI request validation errors (422) use {"detail": ...} instead of {"error": ...}.
        message = payload["error"]["message"] if "error" in payload else str(payload)
        if response.status_code in (400, 422):
            raise ValueError(message)
        raise RuntimeError(f"Simulator HTTP {response.status_code}: {message}")

    @staticmethod
    def format_observation(observation: dict) -> list[dict[str, Any]]:
        state = {key: observation[key] for key in ("ee_pose", "finger_qpos_m", "control_steps")}
        state["action_execution"] = {
            key: value for key, value in observation["action_execution"].items()
            if key in ("requested_control_steps", "executed_control_steps")
        }
        content = [{"type": "text", "text": json.dumps(state, ensure_ascii=False)}]
        for camera in CAMERAS:
            content.extend([
                {"type": "text", "text": f"{camera}:"},
                {"type": "image_url", "image_url": {"url": observation["images"][camera]}},
            ])
        return content


class RoboDojoEnvironment(RobotEnvironment):
    """Require one direct-control call per turn and stop on native episode completion."""

    client: RoboDojoClient

    def validate_action(self, action: Action) -> None:
        if action.error:
            return
        calls = action.tool_calls or []
        if len(calls) != 1 or calls[0].name != TOOL_NAME:
            raise ValueError(f"Each action turn must contain exactly one {TOOL_NAME} call")

    async def step(self, action: Action) -> tuple[list[Message], bool]:
        messages, done = await super().step(action)
        if messages and isinstance(messages[0].content, list):
            # The Responses gateway accepts text tool results and images in user messages.
            state, *labeled_views = messages[0].content
            messages[0].content = state["text"]
            messages.append(Message(role="user", content=labeled_views))
        return messages, done

    def should_stop(self) -> bool:
        return bool(self.client.observation and self.client.observation["done"])
