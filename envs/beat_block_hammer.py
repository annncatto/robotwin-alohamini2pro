from ._base_task import Base_Task
from .utils import *
import sapien
from ._GLOBAL_CONFIGS import *


class beat_block_hammer(Base_Task):

    def setup_demo(self, **kwags):
        params = kwags.get("task_parameters", {})
        self.hammer_handle_width_mm = float(params.get("hammer_handle_width_mm", 36.5))
        self.hammer_reference_width_mm = float(params.get("hammer_reference_width_mm", 20.0))
        # Preserve the previous default q=-0.0601 rad after the normalized
        # gripper range migrated from [0.3, -1.0] to [0.32, -1.8030294104].
        self.hammer_gripper_command = float(params.get("hammer_gripper_command", 0.1790366154))
        self.hammer_grasp_dis_m = float(params.get("hammer_grasp_dis_m", 0.002))
        super()._init_task_env_(**kwags)

    def load_actors(self):
        workspace_offset = self.task_workspace_offset
        self.hammer = create_actor(
            scene=self,
            pose=sapien.Pose(
                # The scaled collision mesh extends 55.5 mm below its local
                # origin.  With the table surface at z=0.74, the previous
                # z=0.783 spawned it about 12.5 mm inside the tabletop and the
                # contact solver launched the 1 g body before the arm arrived.
                np.asarray([0, -0.06, 0.798]) + workspace_offset,
                [0, 0, 0.995, 0.105],
            ),
            modelname="020_hammer",
            convex=True,
            model_id=0,
        )
        block_pose = rand_pose(
            xlim=(np.asarray([-0.25, 0.25]) + workspace_offset[0]).tolist(),
            ylim=(np.asarray([-0.05, 0.15]) + workspace_offset[1]).tolist(),
            zlim=[0.76 + workspace_offset[2]],
            qpos=[1, 0, 0, 0],
            rotate_rand=True,
            rotate_lim=[0, 0, 0.5],
        )
        while abs(block_pose.p[0]) < self.task_min_abs_x or np.sum(pow(block_pose.p[:2], 2)) < 0.001:
            block_pose = rand_pose(
                xlim=(np.asarray([-0.25, 0.25]) + workspace_offset[0]).tolist(),
                ylim=(np.asarray([-0.05, 0.15]) + workspace_offset[1]).tolist(),
                zlim=[0.76 + workspace_offset[2]],
                qpos=[1, 0, 0, 0],
                rotate_rand=True,
                rotate_lim=[0, 0, 0.5],
            )

        self.block = create_box(
            scene=self,
            pose=block_pose,
            half_size=(0.025, 0.025, 0.025),
            color=(1, 0, 0),
            name="box",
            is_static=True,
        )
        # Use a non-degenerate provisional mass while the exact hammer mass and
        # inertia are being measured.  A 1 g rigid body amplifies tiny initial
        # penetrations and gripper impulses into unrealistic launches.
        self.hammer.set_mass(0.10)
        self._apply_hammer_handle_center_compensation()

        self.add_prohibit_area(self.hammer, padding=0.10)
        self.prohibited_area.append([
            block_pose.p[0] - 0.05,
            block_pose.p[1] - 0.05,
            block_pose.p[0] + 0.05,
            block_pose.p[1] + 0.05,
        ])

    def _apply_hammer_handle_center_compensation(self):
        """Align an asymmetric fixed-jaw gripper to the handle width.

        The object JSON already contains a historical partial shift. Compute
        the shift currently encoded along tool +Y and add only the residual
        needed relative to the validated 20 mm TCP baseline.
        """
        contact_to_tool = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ])
        scale = np.asarray(self.hammer.config["scale"], dtype=float)
        pose = np.asarray(self.hammer.config["contact_points_pose"][0], dtype=float).copy()
        tool_rotation_local = pose[:3, :3] @ contact_to_tool
        physical_translation_local = pose[:3, 3] * scale
        current_shift_m = float((tool_rotation_local.T @ physical_translation_local)[1])
        desired_shift_m = -(self.hammer_handle_width_mm - self.hammer_reference_width_mm) / 2000.0
        residual_shift_m = desired_shift_m - current_shift_m
        physical_translation_local += tool_rotation_local @ np.array([0.0, residual_shift_m, 0.0])
        pose[:3, 3] = physical_translation_local / scale
        self.hammer.config["contact_points_pose"][0] = pose.tolist()
        self.hammer_closing_shift = {
            "json_mm": current_shift_m * 1000.0,
            "desired_mm": desired_shift_m * 1000.0,
            "residual_mm": residual_shift_m * 1000.0,
        }

    def play_once(self):
        # Get the position of the block's functional point
        block_pose = self.block.get_functional_point(0, "pose").p
        # Determine which arm to use based on block position (left if block is on left side, else right)
        arm_tag = ArmTag("left" if block_pose[0] < 0 else "right")

        # Grasp the hammer with the selected arm
        print(
            "Diagnostic hammer parameters: "
            f"handle_width_mm={self.hammer_handle_width_mm:g}, "
            f"gripper_command={self.hammer_gripper_command:g}, "
            f"grasp_dis_m={self.hammer_grasp_dis_m:g}, "
            f"closing_shift_mm={self.hammer_closing_shift}"
        )
        self.move(
            self.grasp_actor(
                self.hammer,
                arm_tag=arm_tag,
                pre_grasp_dis=0.12,
                grasp_dis=self.hammer_grasp_dis_m,
                gripper_pos=self.hammer_gripper_command,
            )
        )
        if self.diagnostic_seed is not None:
            self._print_grasp_diagnostic("after_close", arm_tag)
        # Move the hammer upwards
        self.move(self.move_by_displacement(arm_tag, z=0.07, move_axis="arm"))
        if self.diagnostic_seed is not None:
            self._print_grasp_diagnostic("after_lift", arm_tag)

        # Place the hammer on the block's functional point (position 1)
        self.move(
            self.place_actor(
                self.hammer,
                target_pose=self.block.get_functional_point(1, "pose"),
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.06,
                dis=0,
                is_open=False,
            ))

        self.info["info"] = {"{A}": "020_hammer/base0", "{a}": str(arm_tag)}
        return self.info

    def _print_grasp_diagnostic(self, stage, arm_tag):
        entity = self.robot.left_entity
        joint = entity.find_joint_by_name(f"{arm_tag}_gripper")
        qpos = entity.get_qpos()[entity.get_active_joints().index(joint)]
        hammer_pose = self.hammer.get_pose()
        contact_pose = self.hammer.get_contact_point(0, "pose")
        contacts = []
        for contact in self.scene.get_contacts():
            names = [body.entity.name for body in contact.bodies]
            if "020_hammer" not in names:
                continue
            impulses = [float(np.linalg.norm(point.impulse)) for point in contact.points]
            contacts.append({
                "pair": names,
                "max_impulse": round(max(impulses, default=0.0), 7),
            })
        print(
            f"Diagnostic hammer {stage}: gripper_q={float(qpos):.5f}, "
            f"hammer_p={np.round(hammer_pose.p, 5).tolist()}, "
            f"hammer_q={np.round(hammer_pose.q, 5).tolist()}, "
            f"contact_p={np.round(contact_pose.p, 5).tolist()}, "
            f"contact_q={np.round(contact_pose.q, 5).tolist()}, "
            f"tcp_p={np.round((self.robot.get_left_tcp_pose() if arm_tag == 'left' else self.robot.get_right_tcp_pose())[:3], 5).tolist()}, "
            f"contacts={contacts}"
        )

    def check_success(self):
        hammer_target_pose = self.hammer.get_functional_point(0, "pose").p
        block_pose = self.block.get_functional_point(1, "pose").p
        eps = np.array([0.02, 0.02])
        return np.all(abs(hammer_target_pose[:2] - block_pose[:2]) < eps) and self.check_actors_contact(
            self.hammer.get_name(), self.block.get_name())
