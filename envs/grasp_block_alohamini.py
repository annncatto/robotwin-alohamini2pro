"""Minimal AlohaMini2Pro grasp-and-lift diagnostic using a regular block.

This isolates the robot TCP, gripper collision geometry, cuRobo approach, and
contact physics from the asymmetric mass and unstable resting pose of the
beat_block_hammer object.
"""

import numpy as np
import sapien
import transforms3d as t3d

from ._base_task import Base_Task
from .utils import ArmTag, create_box


class grasp_block_alohamini(Base_Task):

    def setup_demo(self, **kwargs):
        params = kwargs.get("task_parameters", {})
        self.block_size_mm = float(params.get("block_size_mm", 20.0))
        self.block_mass_kg = float(params.get("block_mass_kg", 0.05))
        self.pre_grasp_dis_m = float(params.get("pre_grasp_dis_m", 0.12))
        self.grasp_dis_m = float(params.get("grasp_dis_m", 0.0))
        # 0.0798387 under [0.32, -1.8030294104] preserves the previously
        # validated q=0.1505 rad target from command 0.115 under [0.3, -1.0].
        self.gripper_command = float(params.get("gripper_command", 0.0798387432))
        self.lift_distance_m = float(params.get("lift_distance_m", 0.07))
        self.closing_center_shift_mm = float(params.get("closing_center_shift_mm", 0.0))
        self.arm_side = str(params.get("arm_side", "left"))
        if self.block_size_mm <= 0 or self.block_mass_kg <= 0:
            raise ValueError("block_size_mm and block_mass_kg must be positive")
        if self.arm_side not in ("left", "right"):
            raise ValueError("arm_side must be left or right")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # The default 20 mm cube is the validated baseline. Use --task-param
        # block_size_mm=... for controlled size sweeps without editing source.
        half_size = self.block_size_mm / 2000.0
        self.block_initial_z = 0.74 + half_size + 0.001
        self.block = create_box(
            scene=self,
            pose=sapien.Pose(
                np.asarray([-0.10, -0.06, self.block_initial_z])
                + self.task_workspace_offset,
                [1.0, 0.0, 0.0, 0.0],
            ),
            half_size=(half_size, half_size, half_size),
            color=(0.95, 0.75, 0.10),
            name="alohamini_grasp_block",
        )
        self.block.set_mass(self.block_mass_kg)
        self._shift_contact_origins_along_tool_closing_axis()
        self.add_prohibit_area(self.block, padding=0.07)

    def _shift_contact_origins_along_tool_closing_axis(self):
        """Offset object grasp annotations without changing the robot TCP.

        The AlohaMini gripper has one fixed jaw. A contact origin calibrated
        for a 20 mm object puts larger objects underneath the fixed fingertip.
        This task-only offset moves the requested TCP along tool +Y (the jaw
        closing axis); it deliberately does not mutate config.yml.
        """
        if abs(self.closing_center_shift_mm) < 1e-12:
            return
        contact_to_tool = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ])
        scale = np.asarray(self.block.config["scale"], dtype=float)
        shift_tool = np.array([0.0, self.closing_center_shift_mm / 1000.0, 0.0])
        shifted = []
        for raw_pose in self.block.config["contact_points_pose"]:
            pose = np.asarray(raw_pose, dtype=float).copy()
            physical_shift_local = pose[:3, :3] @ contact_to_tool @ shift_tool
            pose[:3, 3] += physical_shift_local / scale
            shifted.append(pose.tolist())
        self.block.config["contact_points_pose"] = shifted

    def play_once(self):
        arm_tag = ArmTag(self.arm_side)
        print(
            "Diagnostic block parameters: "
            f"size_mm={self.block_size_mm:g}, mass_kg={self.block_mass_kg:g}, "
            f"arm={self.arm_side}, pre_grasp_m={self.pre_grasp_dis_m:g}, "
            f"grasp_dis_m={self.grasp_dis_m:g}, gripper_command={self.gripper_command:g}, "
            f"lift_m={self.lift_distance_m:g}, "
            f"closing_center_shift_mm={self.closing_center_shift_mm:g}"
        )
        grasp_sequence = self.grasp_actor(
            self.block,
            arm_tag=arm_tag,
            pre_grasp_dis=self.pre_grasp_dis_m,
            # Reach the annotated block center.  A positive grasp_dis is
            # residual stand-off, not extra penetration; 0.01 left the
            # TCP about 10 mm above the intended pinch center.
            grasp_dis=self.grasp_dis_m,
            # Runtime mapping: q = 0.32 + command * (-1.8030294104 - 0.32).
            gripper_pos=self.gripper_command,
        )
        _, actions = grasp_sequence
        move_targets = [action.target_pose for action in actions if action.action == "move"]
        self.final_grasp_target = move_targets[-1] if move_targets else None
        print(f"Diagnostic block planned_final_tcp={np.round(self.final_grasp_target, 5).tolist()}")
        self.move(grasp_sequence)
        self._print_block_diagnostic("after_close", arm_tag)
        self.move(self.move_by_displacement(arm_tag, z=self.lift_distance_m, move_axis="arm"))
        self._print_block_diagnostic("after_lift", arm_tag)
        self.info["info"] = {"{A}": f"{self.block_size_mm:g} mm yellow block", "{a}": str(arm_tag)}
        return self.info

    def _print_block_diagnostic(self, stage, arm_tag):
        contacts = []
        robot_table_contacts = []
        for contact in self.scene.get_contacts():
            names = [body.entity.name for body in contact.bodies]
            impulses = [float(np.linalg.norm(point.impulse)) for point in contact.points]
            if "table" in names and any(
                name.startswith(("left_", "right_")) for name in names
            ):
                robot_table_contacts.append({
                    "pair": names,
                    "max_impulse": round(max(impulses, default=0.0), 7),
                })
            if self.block.get_name() not in names:
                continue
            points = []
            for point in contact.points:
                impulse = np.asarray(point.impulse, dtype=float)
                if float(np.linalg.norm(impulse)) < 1e-8:
                    continue
                points.append({
                    "p_world": np.round(np.asarray(point.position, dtype=float), 5).tolist(),
                    "impulse": np.round(impulse, 7).tolist(),
                })
            contacts.append({
                "pair": names,
                "max_impulse": round(max(impulses, default=0.0), 7),
                "points": points,
            })
        tcp = (
            self.robot.get_left_tcp_pose()
            if arm_tag == "left"
            else self.robot.get_right_tcp_pose()
        )
        entity = self.robot.left_entity if arm_tag == "left" else self.robot.right_entity
        link_by_name = {link.get_name(): link for link in entity.get_links()}
        fixed_pose = link_by_name[f"{arm_tag}_Fixed_Jaw"].get_entity_pose()
        moving_pose = link_by_name[f"{arm_tag}_Moving_Jaw"].get_entity_pose()
        block_pose = self.block.get_pose()
        fixed_rotation = t3d.quaternions.quat2mat(np.asarray(fixed_pose.q, dtype=float))
        block_in_fixed = fixed_rotation.T @ (
            np.asarray(block_pose.p, dtype=float) - np.asarray(fixed_pose.p, dtype=float)
        )
        tcp_in_fixed = fixed_rotation.T @ (
            np.asarray(tcp[:3], dtype=float) - np.asarray(fixed_pose.p, dtype=float)
        )
        active_joints = entity.get_active_joints()
        arm_joints = self.robot.left_arm_joints if arm_tag == "left" else self.robot.right_arm_joints
        arm_errors = []
        for joint in arm_joints:
            index = active_joints.index(joint)
            arm_errors.append(float(entity.get_qpos()[index] - joint.get_drive_target()[0]))
        print(
            f"Diagnostic block {stage}: "
            f"block_p={np.round(self.block.get_pose().p, 5).tolist()}, "
            f"target_p={np.round(self.final_grasp_target[:3], 5).tolist()}, "
            f"tcp_p={np.round(tcp[:3], 5).tolist()}, "
            f"tcp_minus_target_mm={np.round((np.asarray(tcp[:3]) - np.asarray(self.final_grasp_target[:3])) * 1000, 3).tolist()}, "
            f"fixed_origin_p={np.round(fixed_pose.p, 5).tolist()}, "
            f"moving_origin_p={np.round(moving_pose.p, 5).tolist()}, "
            f"block_in_fixed_mm={np.round(block_in_fixed * 1000, 3).tolist()}, "
            f"tcp_in_fixed_mm={np.round(tcp_in_fixed * 1000, 3).tolist()}, "
            f"arm_error_rad={np.round(arm_errors, 5).tolist()}, "
            f"contacts={contacts}, robot_table_contacts={robot_table_contacts}"
        )

    def check_success(self):
        return (
            float(self.block.get_pose().p[2]) > self.block_initial_z + 0.04
            and not self.check_actors_contact(self.block.get_name(), "table")
        )
