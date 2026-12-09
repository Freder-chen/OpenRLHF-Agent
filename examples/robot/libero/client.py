"""LIBERO simulator client and agent environment."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import httpx

from openrlhf_agent.agentkit.environments import RobotEnvironment
from openrlhf_agent.utils.types import Action, Message, ToolCall

from .protocol import (
    ACTION_TOOL,
    CONTROL_HZ,
    CONTROL_STEP_LIMITS,
    MAX_HOLD_STEPS,
    MAX_ROTATION_RAD,
    MAX_TRANSLATION_M,
    PRIVILEGED_FEEDBACK_TOOL,
    TOOL_NAME,
    validate_target,
)


LIBERO_SYSTEM_PROMPT = """
You control a Franka Panda using its fixed external RGB view, wrist RGB view and synchronized proprioception.
Complete the task within {max_control_steps} physical control steps{turn_limit}.
Check the scene and measured pose after each motion.

The action and measured EEF pose both locate the Panda grip_site.
Coordinates are metres in the fixed robot base (+x forward, +y left, +z up).
The absolute unit quaternion is [w,x,y,z] and maps grip_site axes into the base.
For each pad, center = center_at_zero_m + axis_per_positive_qpos * finger_qpos_m, in grip_site coordinates.
The two measured joints are ordered left, right. gripper_closed=true commands closing and false commands opening.
Gripper opening is the measured finger joint separation in metres.

Camera poses map optical coordinates (+X right, +Y down, +Z forward before image flips) into the named parent.
The external camera is relative to the base and the wrist camera to grip_site.
Use the EEF pose accompanying that image to place the wrist view in the base.
For optical coordinates [X,Y,Z], the supplied signed JPEG intrinsics project [X/Z,Y/Z,1] to pixel [u,v,1], with (0,0) at the top-left pixel center.
A pixel gives a ray. Assess depth using both views, visible geometry and motion feedback.

Each action turn calls execute_eef_target exactly once with one absolute pose, gripper command, steps and a short reason.
Choose 1–{max_hold_steps} steps at {control_hz} Hz.
The target must be within {max_translation_m} m and {max_rotation_rad} rad of the latest measured EEF pose.
The controller tracks the same target on every step. Shorter holds give earlier visual feedback. Motion may fall short.
Check measured pose, finger opening and RGB before deciding whether a grasp or placement succeeded.
Simulation pauses during inference. Invalid calls use one turn and zero control steps.
A history-summary request requires text only.
""".strip()


def format_system_prompt(max_steps: int | None, max_control_steps: int) -> str:
    return LIBERO_SYSTEM_PROMPT.format(
        turn_limit=f" and {max_steps} action turns" if max_steps is not None else "",
        max_control_steps=max_control_steps, control_hz=CONTROL_HZ,
        max_hold_steps=MAX_HOLD_STEPS, max_translation_m=MAX_TRANSLATION_M,
        max_rotation_rad=MAX_ROTATION_RAD,
    )


class LiberoClient:
    """Manage one LIBERO episode through a local HTTP simulator server."""

    def __init__(
        self,
        *,
        suite: str,
        task_id: int,
        init_state_id: int | None = None,
        seed: int | None = None,
        base_url: str = "http://127.0.0.1:8010",
        privileged_feedback: bool = False,
    ) -> None:
        self.session_id = uuid4().hex
        self.config: dict[str, Any] = {
            "suite": suite,
            "task_id": task_id,
            "init_state_id": init_state_id,
            "seed": seed,
            "max_control_steps": CONTROL_STEP_LIMITS.get(suite, 80),
        }
        self.http = httpx.AsyncClient(
            base_url=base_url,
            timeout=None,
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        self.calibration: dict[str, Any] | None = None
        self.task_description: str | None = None
        self.observation: dict[str, Any] | None = None
        self.tools = [ACTION_TOOL]
        self.privileged_feedback = privileged_feedback
        if privileged_feedback:
            self.tools.append(PRIVILEGED_FEEDBACK_TOOL)

    @property
    def success(self) -> bool:
        return bool(self.observation and self.observation["success"])

    @property
    def done(self) -> bool:
        if self.observation is None:
            return False
        return self.success or self.observation["control_steps"] >= self.config["max_control_steps"]

    def format_observation(
        self,
        observation: dict[str, Any],
        *,
        task_description: str | None = None,
    ) -> list[dict[str, Any]]:
        content = [
            {
                "type": "text",
                "text": f'\nGripper opening: {observation["gripper_opening_m"]} m',
            },
            {"type": "text", "text": "\nAgent view:"},
            {
                "type": "image_url",
                "image_url": {"url": observation["agentview_image"]},
            },
            {"type": "text", "text": "\nWrist view:"},
            {
                "type": "image_url",
                "image_url": {"url": observation["wrist_image"]},
            },
        ]
        if task_description is not None:
            context = f"Task: {task_description}\nInstallation calibration: {json.dumps(self.calibration)}"
            content.insert(0, {"type": "text", "text": context})
        state = {
            name: observation[name]
            for name in ("ee_position_m", "ee_quaternion_wxyz", "finger_qpos_m", "control_steps", "max_control_steps")
            if name in observation and observation[name] is not None
        }
        if state:
            content.insert(0, {"type": "text", "text": json.dumps(state)})
        return content

    async def new(self) -> None:
        session = await self._request("new", self.config)
        self.task_description = session["task"]
        self.calibration = session["calibration"]
        self.observation = await self._request("observe", {})

    def context_messages(self) -> list[Message]:
        """Render the task and latest cached observation without simulator requests."""

        return [
            Message(
                role="user",
                content=self.format_observation(
                    self.observation,
                    task_description=self.task_description,
                ),
            )
        ]

    async def execute_tool(
        self,
        call: ToolCall,
    ) -> str | list[dict[str, Any]]:
        arguments = call.arguments or {}
        if call.name == TOOL_NAME:
            await self._request(TOOL_NAME, arguments)
            self.observation = await self._request("observe", {})
            return self.format_observation(self.observation)

        if call.name == "privileged_feedback" and self.privileged_feedback:
            if arguments:
                raise ValueError("privileged_feedback takes no arguments")
            return json.dumps(
                await self._request("inspect_task_state", {}),
                ensure_ascii=False,
            )

        raise KeyError(f"Unknown tool '{call.name}'.")

    async def close(self) -> None:
        if self.http.is_closed:
            return
        try:
            if self.task_description is not None:
                await self._request("close", {})
        finally:
            self.task_description = None
            self.calibration = None
            self.observation = None
            await self.http.aclose()

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
    ) -> Any:
        response = await self.http.post(
            f"/sessions/{self.session_id}/{method}",
            json=params,
        )
        try:
            payload = response.json()
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Simulator returned HTTP {response.status_code}: {response.text[:200]}"
            ) from None
        if response.is_error:
            error = payload["error"]
            message = str(error.get("message", "Unknown simulator error"))
            if error["type"] == "ValueError":
                raise ValueError(message)
            raise RuntimeError(message)
        return payload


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
        if call.name == "privileged_feedback" and self.client.privileged_feedback:
            if call.arguments:
                raise ValueError("privileged_feedback takes no arguments")
            return
        if call.name != TOOL_NAME:
            raise ValueError(f"Each action turn must contain one valid {TOOL_NAME} call")
        validate_target(call.arguments or {}, self.client.observation)

    def should_stop(self) -> bool:
        return self.client.done
