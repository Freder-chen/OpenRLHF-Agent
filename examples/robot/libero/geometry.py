"""Geometry for the loaded LIBERO Panda, expressed in the controller's grip_site frame."""

import numpy as np
from scipy.spatial.transform import Rotation

from .protocol import vlm_image_size


def pose_matrix(position, rotation):
    pose = np.eye(4)
    pose[:3, :3] = np.reshape(rotation, (3, 3))
    pose[:3, 3] = position
    return pose


def pose_fields(pose):
    xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return pose[:3, 3].tolist(), np.roll(xyzw, 1).tolist()


class PandaGeometry:
    def __init__(self, environment):
        self.sim = environment.sim
        self.robot = environment.robots[0]
        root = self.robot.robot_model.root_body
        self.world_from_base = pose_matrix(self.sim.data.get_body_xpos(root), self.sim.data.get_body_xmat(root))
        self.base_from_world = np.linalg.inv(self.world_from_base)

    def world_from_grip(self):
        site = self.robot.eef_site_id
        return pose_matrix(self.sim.data.site_xpos[site], self.sim.data.site_xmat[site])

    def measured_pose(self):
        position, quat = pose_fields(self.base_from_world @ self.world_from_grip())
        return {"ee_position_m": position, "ee_quaternion_wxyz": quat}

    def world_target(self, position, quaternion_wxyz):
        rotation = Rotation.from_quat(np.roll(quaternion_wxyz, -1))
        return self.world_from_base @ pose_matrix(position, rotation.as_matrix())

    def osc_action(self, target_world, gripper_closed):
        current = self.world_from_grip()
        translation = target_world[:3, 3] - current[:3, 3]
        rotation = Rotation.from_matrix(target_world[:3, :3] @ current[:3, :3].T).as_rotvec()
        error = np.concatenate((translation, rotation))
        # Invert robosuite OSC's per-axis scale_action using the loaded controller limits.
        ctrl = self.robot.controller
        fraction = np.clip((error - ctrl.output_min) / (ctrl.output_max - ctrl.output_min), 0, 1)
        command = ctrl.input_min + fraction * (ctrl.input_max - ctrl.input_min)
        return np.append(command, 1.0 if gripper_closed else -1.0)

    def calibration(self, observation, image_convention):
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
        return {"cameras": cameras, "pads_in_grip_site": pads}
