"""Dual-X5 tool contract and HTTP-boundary argument normalization."""

import math

from examples.robot.common import normalize_quaternion

CONTROL_HZ = 25
MAX_HOLD_STEPS = 5
MAX_TRANSLATION_M = 0.05
MAX_ROTATION_RAD = 0.35
ARMS = ("left", "right")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
TOOL_NAME = "execute_eef_target"

_ARM_PARAMETERS = {
    "type": "object",
    "properties": {
        "position": {
            "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
            "description": (
                "Absolute link6 [x,y,z] in environment-origin metres, at most "
                f"{MAX_TRANSLATION_M} m from the measured pose."
            ),
        },
        "quaternion_wxyz": {
            "type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
            "description": (
                "Absolute link6 orientation [w,x,y,z] in the environment frame, at most "
                f"{MAX_ROTATION_RAD} rad from the measurement. Normalized before use."
            ),
        },
        "gripper_closed": {
            "type": "boolean",
            "description": "True commands closing throughout the hold. False commands opening.",
        },
    },
    "required": ["position", "quaternion_wxyz", "gripper_closed"],
    "additionalProperties": False,
}

ACTION_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Track absolute poses with one or both X5 arms and return measured state and three RGB views. "
            "An omitted arm holds its measured pose and keeps its gripper target. "
            "Either arm exceeding the motion limits rejects the entire call before any movement."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "object",
                    "properties": {"left": _ARM_PARAMETERS, "right": _ARM_PARAMETERS},
                    "anyOf": [{"required": ["left"]}, {"required": ["right"]}],
                    "additionalProperties": False,
                },
                "steps": {
                    "type": "integer", "minimum": 1, "maximum": MAX_HOLD_STEPS,
                    "description": f"Shared control steps for both arms at {CONTROL_HZ} Hz, including gripper-only actions.",
                },
                "reason": {
                    "type": "string", "minLength": 1,
                    "description": "Briefly describe the visible evidence and purpose of these targets.",
                },
            },
            "required": ["target", "steps", "reason"],
            "additionalProperties": False,
        },
        "strict": False,
    },
}


def _vector(value, length: int, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    try:
        if any(type(component) not in (int, float) or not math.isfinite(component) for component in value):
            raise ValueError(f"{name} must contain finite numbers")
        return [float(component) for component in value]
    except OverflowError:
        raise ValueError(f"{name} must contain finite numbers") from None


def validate_target(arguments: dict) -> dict:
    """Normalize external arguments once; measured-pose limits belong to the simulator."""

    if not isinstance(arguments, dict) or set(arguments) != {"target", "steps", "reason"}:
        raise ValueError(f"{TOOL_NAME} requires target, steps and reason")
    targets = arguments["target"]
    if not isinstance(targets, dict) or not targets or set(targets) - set(ARMS):
        raise ValueError("target must contain left and/or right")
    steps = arguments["steps"]
    if type(steps) is not int or not 1 <= steps <= MAX_HOLD_STEPS:
        raise ValueError(f"steps must be an integer from 1 to {MAX_HOLD_STEPS}")
    reason = arguments["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a nonempty string")
    normalized = {}
    for side, target in targets.items():
        if not isinstance(target, dict) or set(target) != set(_ARM_PARAMETERS["properties"]):
            raise ValueError(f"target.{side} requires position, quaternion_wxyz and gripper_closed")
        position = _vector(target["position"], 3, f"target.{side}.position")
        quaternion = _vector(target["quaternion_wxyz"], 4, f"target.{side}.quaternion_wxyz")
        quaternion = normalize_quaternion(
            quaternion, name=f"target.{side}.quaternion_wxyz",
        )
        if type(target["gripper_closed"]) is not bool:
            raise ValueError(f"target.{side}.gripper_closed must be a boolean")
        normalized[side] = {
            "position": position,
            "quaternion_wxyz": quaternion,
            "gripper_closed": target["gripper_closed"],
        }
    return {"target": normalized, "steps": steps, "reason": reason}
