"""Shared LIBERO action contract, control limits, and image dimensions."""

import math


CONTROL_HZ = 20
CONTROL_STEP_LIMITS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
MAX_HOLD_STEPS = 5
MAX_TRANSLATION_M = 0.05
MAX_ROTATION_RAD = 0.35

RENDER_SIDE = 512
VLM_IMAGE_MAX_SIDE = 384
VLM_JPEG_QUALITY = 90

TOOL_NAME = "execute_eef_target"

ACTION_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Track one absolute Panda grip_site pose for the selected control steps and return measured feedback.",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "object",
                    "properties": {
                        "position": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": (
                                "Absolute [x,y,z] in robot-base metres, at most "
                                f"{MAX_TRANSLATION_M} m from the measured grip_site."
                            ),
                        },
                        "quaternion_wxyz": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": (
                                "Absolute grip_site orientation [w,x,y,z] in the base frame, "
                                f"at most {MAX_ROTATION_RAD} rad from the measurement."
                            ),
                        },
                        "gripper_closed": {
                            "type": "boolean",
                            "description": "True commands closing throughout the hold. False commands opening.",
                        },
                    },
                    "required": ["position", "quaternion_wxyz", "gripper_closed"],
                    "additionalProperties": False,
                },
                "steps": {"type": "integer", "minimum": 1, "maximum": MAX_HOLD_STEPS},
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Briefly describe the visible evidence and purpose of this target.",
                },
            },
            "required": ["target", "steps", "reason"],
            "additionalProperties": False,
        },
    },
}

PRIVILEGED_FEEDBACK_TOOL = {
    "type": "function",
    "function": {
        "name": "privileged_feedback",
        "description": "Training only. Calling this tool incurs a penalty, so use it only when necessary. Returns the target position, gripper contact, and goal offset.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


def get_control_step_limit(suite: str) -> int:
    return CONTROL_STEP_LIMITS.get(suite, 80)


def validate_target(arguments, measured_pose):
    """Check motion limits and return the normalized target orientation."""
    if not 1 <= arguments["steps"] <= MAX_HOLD_STEPS:
        raise ValueError(f"steps must be from 1 to {MAX_HOLD_STEPS}")

    target = arguments["target"]
    position = target["position"]
    quaternion = target["quaternion_wxyz"]

    scale = max(map(abs, quaternion))
    if scale == 0:
        raise ValueError("quaternion_wxyz must be nonzero")
    scaled = [component / scale for component in quaternion]
    norm = math.sqrt(sum(component * component for component in scaled))
    if not math.isfinite(norm):
        raise ValueError("quaternion_wxyz must contain finite numbers")
    quaternion = [component / norm for component in scaled]

    if not math.dist(position, measured_pose["ee_position_m"]) <= MAX_TRANSLATION_M + 1e-12:
        raise ValueError(f"target exceeds {MAX_TRANSLATION_M} m from the measured grip_site")

    current = measured_pose["ee_quaternion_wxyz"]
    dot = abs(sum(component * measured for component, measured in zip(quaternion, current)))
    if 2 * math.acos(min(1.0, dot)) > MAX_ROTATION_RAD + 1e-12:
        raise ValueError(f"target exceeds {MAX_ROTATION_RAD} rad from the measured grip_site")
    return quaternion


def vlm_image_size(width, height):
    """Return the delivered (width, height), preserving aspect ratio without upscaling."""
    long_side = max(width, height)
    if long_side <= VLM_IMAGE_MAX_SIDE:
        return width, height
    scale = VLM_IMAGE_MAX_SIDE / long_side
    return max(1, round(width * scale)), max(1, round(height * scale))
