from __future__ import annotations

import hashlib
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d
import yaml

from assets.embodiments.alohamini2pro.sapien_adapter import AlohaMini2ProSapienAdapter
from script.check_alohamini_urdf import audit_urdf, parse_joint_metadata
from script.map_alohamini_hardware import load_mapping, mapped_gripper_q


ASSET_DIR = Path(__file__).resolve().parents[1]


class AlohaMini2ProAssetTest(unittest.TestCase):
    def setUp(self):
        self.adapter = AlohaMini2ProSapienAdapter(ASSET_DIR)

    def test_urdf_is_one_connected_tree(self):
        root = ET.parse(self.adapter.urdf_path).getroot()
        links = {element.get("name") for element in root.findall("link")}
        joints = root.findall("joint")
        children = [joint.find("child").get("link") for joint in joints]
        parents = [joint.find("parent").get("link") for joint in joints]

        self.assertEqual(len(links), 29)
        self.assertEqual(len(joints), 28)
        self.assertEqual(len(children), len(set(children)), "A link has multiple parent joints")
        self.assertEqual(links - set(children), {"root"})
        self.assertTrue(set(children).issubset(links))
        self.assertTrue(set(parents).issubset(links))

    def test_standalone_right_arm_urdf_is_one_loadable_tree(self):
        path = ASSET_DIR / "urdf" / "alohamini2pro_right_arm.urdf"
        root = ET.parse(path).getroot()
        links = {element.get("name") for element in root.findall("link")}
        joints = root.findall("joint")
        children = {joint.find("child").get("link") for joint in joints}
        self.assertEqual(len(links), 9)
        self.assertEqual(len(joints), 8)
        self.assertEqual(links - children, {"right_Base"})
        self.assertEqual(
            sum(joint.get("type") != "fixed" for joint in joints),
            7,
        )

    def test_moving_jaw_vhacd_assets_are_complete(self):
        config_path = ASSET_DIR / "config" / "collision_generation.yaml"
        with config_path.open(encoding="utf-8") as file:
            generation = yaml.safe_load(file)["moving_jaw_vhacd"]

        source = (config_path.parent / generation["source"]).resolve()
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), generation["source_sha256"])
        pieces = sorted((config_path.parent / "../collision_meshes").resolve().glob("moving_jaw_vhacd_*.stl"))
        self.assertEqual(len(pieces), generation["parameters"]["maxConvexHulls"])

        expected = {f"../collision_meshes/{path.name}" for path in pieces}
        for urdf_name, sides in (
            ("alohamini2pro.urdf", ("left", "right")),
            ("alohamini2pro_right_arm.urdf", ("right",)),
        ):
            root = ET.parse(ASSET_DIR / "urdf" / urdf_name).getroot()
            links = {link.get("name"): link for link in root.findall("link")}
            for side in sides:
                moving = links[f"{side}_Moving_Jaw"]
                filenames = {
                    mesh.get("filename")
                    for mesh in moving.findall("collision/geometry/mesh")
                }
                self.assertEqual(filenames, expected)

    def test_standard_dh_matches_standalone_urdf_fk(self):
        urdf_path = ASSET_DIR / "urdf" / "alohamini2pro_right_arm.urdf"
        with (ASSET_DIR / "config" / "right_arm_kinematics.yaml").open(encoding="utf-8") as file:
            kinematics = yaml.safe_load(file)
        dh_config = kinematics["standard_dh"]
        rows = dh_config["rows"]
        root = ET.parse(urdf_path).getroot()
        joints = {joint.get("name"): joint for joint in root.findall("joint")}

        def origin_transform(joint):
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            transform = np.eye(4)
            transform[:3, :3] = t3d.euler.euler2mat(*rpy, axes="sxyz")
            transform[:3, 3] = xyz
            return transform

        def urdf_fk(q):
            transform = np.eye(4)
            for name, value in zip(kinematics["joint_order"], q, strict=True):
                joint = joints[name]
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                rotation = np.eye(4)
                rotation[:3, :3] = t3d.axangles.axangle2mat(axis, float(value))
                transform = transform @ origin_transform(joint) @ rotation
            return transform

        def dh_transform(a, alpha, d, theta):
            c, s = np.cos(theta), np.sin(theta)
            ca, sa = np.cos(alpha), np.sin(alpha)
            return np.array([
                [c, -s * ca, s * sa, a * c],
                [s, c * ca, -c * sa, a * s],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ])

        def dh_fk(q):
            transform = np.asarray(dh_config["base_transform"], dtype=float)
            for row, value in zip(rows, q, strict=True):
                transform = transform @ dh_transform(
                    float(row["a"]),
                    float(row["alpha"]),
                    float(row["d"]),
                    float(value) + float(row["theta_offset"]),
                )
            return transform @ np.asarray(dh_config["tool_transform"], dtype=float)

        rng = np.random.default_rng(7)
        for q in rng.uniform(-1.0, 1.0, size=(50, 6)):
            self.assertTrue(np.allclose(urdf_fk(q), dh_fk(q), atol=1e-10))

    def test_gripper_mapping_is_normalized_and_provisional(self):
        mapping = self.adapter.gripper_config["mapping"]
        self.assertFalse(mapping["calibrated"])
        self.assertAlmostEqual(self.adapter.gripper_command_to_joint(0.0), 0.32)
        self.assertAlmostEqual(self.adapter.gripper_command_to_joint(1.0), -1.8030294104)
        self.assertAlmostEqual(self.adapter.gripper_command_to_joint(-2.0), 0.32)
        self.assertAlmostEqual(self.adapter.gripper_command_to_joint(2.0), -1.8030294104)

    def test_hardware_gripper_mapping_uses_encoder_radians(self):
        entry = {
            "reference_tick": 2048,
            "reference_q_rad": 0.32,
            "sign": -1,
            "joint_per_encoder_ratio": 1.0,
        }
        self.assertAlmostEqual(mapped_gripper_q(2048, entry, 4096), 0.32)
        self.assertAlmostEqual(mapped_gripper_q(3432, entry, 4096), -1.8030294104337272)

    def test_left_hardware_mapping_is_read_only_alias_of_single_arm_calibration(self):
        config_dir = ASSET_DIR / "config"
        right = load_mapping(config_dir / "hardware_joint_map_right.yaml", "right")
        left = load_mapping(config_dir / "hardware_joint_map_left.yaml", "left")

        self.assertEqual(left["calibration_source_side"], "right")
        self.assertIn("_read_only_calibration_alias", left)
        self.assertEqual(left["ticks_per_revolution"], right["ticks_per_revolution"])
        self.assertEqual(left["joints"], right["joints"])

    def test_robotwin_runtime_and_split_configs_do_not_drift(self):
        with (ASSET_DIR / "config.yml").open(encoding="utf-8") as file:
            runtime = yaml.safe_load(file)
        with (ASSET_DIR / "config" / "kinematics.yaml").open(encoding="utf-8") as file:
            kinematics = yaml.safe_load(file)

        mapping = self.adapter.gripper_config["mapping"]
        self.assertTrue(np.allclose(
            runtime["gripper_scale"],
            [mapping["joint_closed"], mapping["joint_open"]],
        ))
        self.assertAlmostEqual(runtime["initial_gripper_command"], self.adapter.gripper_config["initial_command"])

        expected_tcp_tool = np.array([runtime["gripper_bias"], 0.0, 0.0]) - np.asarray(
            runtime["gripper_center_offset"], dtype=float
        )
        tool_frames = kinematics["tool_frames"]
        self.assertTrue(np.allclose(expected_tcp_tool, tool_frames["tcp_tool_m"]))
        self.assertTrue(np.allclose(runtime["delta_matrix"], tool_frames["delta_matrix"]))
        self.assertTrue(np.allclose(
            runtime["global_trans_matrix"], tool_frames["wrist_joint_to_end_link"]
        ))

        articulation = self.adapter.articulation_config
        self.assertTrue(np.allclose(runtime["robot_pose"][0][:3], articulation["root_pose"]["position"]))
        self.assertTrue(np.allclose(runtime["robot_pose"][0][3:], articulation["root_pose"]["quaternion_wxyz"]))
        self.assertAlmostEqual(
            runtime["fixed_joint_positions"]["vertical_move"],
            articulation["initial_qpos"]["vertical_move"],
        )
        arm_names = (
            "shoulder_pan", "shoulder_lift", "elbow_flex",
            "wrist_flex", "wrist_yaw_joint", "wrist_roll",
        )
        for side_index, side in enumerate(("left", "right")):
            split_home = [articulation["initial_qpos"][f"{side}_{name}"] for name in arm_names]
            self.assertTrue(np.allclose(runtime["homestate"][side_index], split_home))
            self.assertAlmostEqual(
                articulation["initial_qpos"][f"{side}_gripper"], mapping["joint_open"]
            )

    def test_joint_diagnostic_uses_urdf_topology(self):
        metadata = parse_joint_metadata(self.adapter.urdf_path)
        elbow = metadata["left_elbow_flex"]
        self.assertEqual(elbow.parent, "left_Upper_Arm")
        self.assertEqual(elbow.child, "left_Lower_Arm")
        self.assertEqual(elbow.axis, (0.0, 0.0, -1.0))
        self.assertEqual(
            elbow.descendants,
            (
                "left_Lower_Arm",
                "left_Wrist_Pitch_Roll",
                "left_wrist_yaw",
                "left_Fixed_Jaw",
                "left_Moving_Jaw",
                "left_camera",
            ),
        )

    def test_urdf_numeric_audit_and_measured_mass_constraints(self):
        audit = audit_urdf(self.adapter.urdf_path)
        self.assertTrue(audit["passed"], audit["issues"])
        self.assertEqual(audit["tree"]["active_joint_count"], 18)
        self.assertFalse(any("10.095025954" in warning for warning in audit["warnings"]))

        root = ET.parse(self.adapter.urdf_path).getroot()
        masses = {
            link.get("name"): float(link.find("inertial/mass").get("value"))
            for link in root.findall("link")
            if link.find("inertial/mass") is not None
        }
        left = sum(value for name, value in masses.items() if name.startswith("left_"))
        right = sum(value for name, value in masses.items() if name.startswith("right_"))
        carriage = masses["vertical_link"] + masses["chest_camera"]
        self.assertAlmostEqual(sum(masses.values()), 16.0, places=8)
        self.assertAlmostEqual(left, 2.0, places=8)
        self.assertAlmostEqual(right, 2.0, places=8)
        self.assertAlmostEqual(carriage + left + right, 5.1, places=8)

    def test_installed_sts3095_c002_limits_are_consistent(self):
        config_path = ASSET_DIR / "config" / "actuator_parameters.yaml"
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)

        override = config["source"]["installed_variant_overrides"]["sts3095_c002"]
        snapshot = (config_path.parent / override["path"]).resolve()
        self.assertEqual(hashlib.sha256(snapshot.read_bytes()).hexdigest(), override["sha256"])

        servo = config["servos"]["sts3095_c002"]
        expected_loaded_speed = servo["no_load_speed_rad_s"] * (
            1.0 - servo["rated_torque_nm"] / servo["stall_torque_nm"]
        )
        self.assertAlmostEqual(servo["rated_load_speed_rad_s"], expected_loaded_speed)
        self.assertAlmostEqual(servo["simulation_velocity_limit_rad_s"], 2.48)
        self.assertAlmostEqual(servo["simulation_force_limit_nm"], 2.21)

        lift = config["joint_mapping"]["lift"]
        self.assertAlmostEqual(lift["simulation_velocity_limit_m_s"], 0.05)
        self.assertAlmostEqual(lift["simulation_force_limit_n"], 74.2)

        joints = {
            joint.get("name"): joint
            for joint in ET.parse(self.adapter.urdf_path).getroot().findall("joint")
        }
        for name in (
            "left_shoulder_lift",
            "left_elbow_flex",
            "right_shoulder_lift",
            "right_elbow_flex",
        ):
            limit = joints[name].find("limit")
            self.assertAlmostEqual(float(limit.get("velocity")), 2.48)
            self.assertAlmostEqual(float(limit.get("effort")), 2.21)
        lift_limit = joints["vertical_move"].find("limit")
        self.assertAlmostEqual(float(lift_limit.get("velocity")), 0.05)
        self.assertAlmostEqual(float(lift_limit.get("effort")), 74.2)

    def test_physics_load_preserves_mass_and_holds_initial_pose(self):
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        scene.set_timestep(self.adapter.timestep)
        articulation = self.adapter.load(scene, physics_only=True, apply_srdf=True)

        self.assertEqual(len(self.adapter.joint_names), 18)
        self.assertEqual(set(self.adapter.joint_names), set(self.adapter.initial_qpos))
        self.assertFalse(self.adapter.physical_config["mass_policy"]["override_all_links"])

        total_mass = sum(float(link.get_mass()) for link in articulation.get_links())
        self.assertAlmostEqual(total_mass, 16.0, places=5)

        for _ in range(250):
            self.adapter.step(scene)
        max_error = max(abs(item["error"]) for item in self.adapter.target_errors())
        self.assertLess(max_error, 1e-4)
        self.assertTrue(np.all(np.isfinite(articulation.get_qpos())))

    def test_runtime_tool_frame_and_tcp_are_consistent(self):
        with (ASSET_DIR / "config.yml").open(encoding="utf-8") as file:
            runtime = yaml.safe_load(file)
        delta = np.asarray(runtime["delta_matrix"], dtype=float)
        global_trans = np.asarray(runtime["global_trans_matrix"], dtype=float)

        self.assertTrue(np.allclose(delta.T @ delta, np.eye(3)))
        self.assertAlmostEqual(float(np.linalg.det(delta)), 1.0)
        self.assertTrue(np.allclose(delta[:, 0], [0.0, 0.0, 1.0]))

        tcp_tool = np.array([runtime["gripper_bias"], 0.0, 0.0]) - np.asarray(
            runtime["gripper_center_offset"], dtype=float
        )
        tcp_fixed = delta @ tcp_tool
        self.assertTrue(np.allclose(tcp_fixed, [-0.00400, 0.00126, 0.09999], atol=1e-5))

        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        articulation = self.adapter.load(scene, physics_only=True, apply_srdf=True)
        for side in ("left", "right"):
            wrist = articulation.find_joint_by_name(f"{side}_wrist_roll").get_global_pose()
            fixed = articulation.find_link_by_name(f"{side}_Fixed_Jaw").get_entity_pose()
            wrist_rotation = t3d.quaternions.quat2mat(wrist.q)
            fixed_rotation = t3d.quaternions.quat2mat(fixed.q)
            self.assertTrue(np.allclose(wrist_rotation.T @ fixed_rotation, global_trans, atol=2e-6))

        # Planning converts tool->Fixed_Jaw with inv(delta); feedback multiplies
        # by delta, so orientation must round-trip exactly.
        sample_tool_rotation = t3d.euler.euler2mat(0.2, -0.4, 0.7)
        fixed_rotation = sample_tool_rotation @ np.linalg.inv(delta)
        self.assertTrue(np.allclose(fixed_rotation @ delta, sample_tool_rotation))


if __name__ == "__main__":
    unittest.main()
