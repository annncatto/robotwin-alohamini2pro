#!/usr/bin/env python3
"""Standalone AlohaMini2Pro URDF and first-frame calibration utility.

This intentionally does not import RoboTwin's Robot class: importing Robot also
imports cuRobo and turns a geometry check into a GPU motion-planning test.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from assets.embodiments.alohamini2pro.sapien_adapter import (  # noqa: E402
    AlohaMini2ProSapienAdapter,
)


DEFAULT_CONFIG = REPO_ROOT / "assets/embodiments/alohamini2pro/config.yml"


@dataclass
class CollisionProxy:
    link_name: str
    local_pose: sapien.Pose
    entity: sapien.Entity


@dataclass(frozen=True)
class JointMetadata:
    name: str
    joint_type: str
    parent: str
    child: str
    axis: tuple[float, float, float]
    descendants: tuple[str, ...]


@dataclass
class LinkMarker:
    link_name: str
    role: str
    entity: sapien.Entity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="只加载 AlohaMini URDF，检查首帧、单关节运动和物理接触；不启动 cuRobo。"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--list-joints", action="store_true", help="打印活动关节和当前值后退出。")
    parser.add_argument("--audit-only", action="store_true", help="只做 URDF 数值审计，不创建 SAPIEN Scene。")
    parser.add_argument(
        "--set-joint",
        action="append",
        default=[],
        metavar="NAME=RAD",
        help="静态设置关节角，可重复传入。例：--set-joint left_gripper=0.45",
    )
    parser.add_argument(
        "--sweep",
        nargs=4,
        metavar=("JOINT", "START_RAD", "END_RAD", "STEPS"),
        help="逐点扫描一个关节。只用于已确认的安全范围。",
    )
    parser.add_argument("--hold-seconds", type=float, default=0.6, help="扫描每个点停留时间。")
    parser.add_argument("--duration", type=float, default=0.0, help="非扫描模式运行秒数；0 表示 Viewer 关闭前持续运行。")
    parser.add_argument("--settle-steps", type=int, default=250, help="初始化后静置的物理步数。")
    parser.add_argument("--timestep", type=float, default=1 / 250)
    parser.add_argument(
        "--gravity-compensation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="每个物理步施加 articulation passive force；默认开启。用 --no-gravity-compensation 检查纯 PD 下沉。",
    )
    parser.add_argument("--no-viewer", action="store_true", help="仅运行物理检查，适合 SSH/无图形环境。")
    parser.add_argument("--show-collision", action="store_true", help="用红色半透明模型叠加显示 URDF collision。")
    parser.add_argument(
        "--inspect-joint",
        metavar="JOINT",
        help="显示并打印指定关节的局部 XYZ、正运动轴、parent/child 和随动子树。",
    )
    parser.add_argument("--frame-axis-length", type=float, default=0.10, help="关节坐标轴显示长度，单位 m。")
    parser.add_argument("--frame-axis-radius", type=float, default=0.003, help="关节坐标轴显示半径，单位 m。")
    parser.add_argument(
        "--ignore-srdf",
        action="store_true",
        help="不应用 SRDF 碰撞排除，用于检查被排除的原始内部重叠。默认与正式加载一致，会应用 SRDF。",
    )
    parser.add_argument("--contact-threshold", type=float, default=1e-5, help="报告接触的最小总冲量。")
    parser.add_argument("--report-json", type=Path, help="将 qpos 和接触摘要写入 JSON。")
    parser.add_argument(
        "--verdict",
        choices=("unreviewed", "pass", "fail"),
        default="unreviewed",
        help="写入报告的人工验收结论；默认 unreviewed。",
    )
    parser.add_argument("--operator", default="", help="写入报告的操作者/复核人。")
    parser.add_argument("--notes", default="", help="写入报告的人工备注。")
    parser.add_argument(
        "--prompt-verdict",
        action="store_true",
        help="运行结束后在终端询问 pass/fail 并写入报告；不影响默认非交互运行。",
    )
    parser.add_argument("--camera-x", type=float, default=0.55)
    parser.add_argument("--camera-y", type=float, default=0.35)
    parser.add_argument("--camera-z", type=float, default=1.45)
    return parser.parse_args()


def make_scene(with_viewer: bool, timestep: float):
    engine = None
    renderer = None
    viewer = None
    if with_viewer:
        engine = sapien.Engine()
        renderer = sapien.SapienRenderer()
        engine.set_renderer(renderer)
        scene = engine.create_scene(sapien.SceneConfig())
    else:
        # SAPIEN 3's default Scene also constructs a Vulkan RenderSystem. A
        # physics-only SSH check should not require a display/Vulkan device.
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    scene.set_timestep(timestep)
    scene.default_physical_material = scene.create_physical_material(0.6, 0.5, 0.0)
    if with_viewer:
        scene.add_ground(0.0)
    else:
        ground_builder = scene.create_actor_builder()
        ground_builder.set_physx_body_type("static")
        ground_builder.add_box_collision(
            pose=sapien.Pose([0.0, 0.0, -0.025]),
            half_size=[3.0, 3.0, 0.025],
        )
        ground_builder.build(name="ground")
    if with_viewer:
        scene.set_ambient_light([0.55, 0.55, 0.55])
        scene.add_directional_light([0.2, 0.5, -1.0], [1.0, 1.0, 1.0], shadow=True)
        from sapien.utils.viewer import Viewer

        viewer = Viewer(renderer)
        viewer.set_scene(scene)
    return engine, renderer, scene, viewer


def add_table(scene: sapien.Scene, table_height: float = 0.74, with_visual: bool = True):
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("static")
    pose = sapien.Pose([0.0, 0.0, table_height - 0.025])
    builder.add_box_collision(pose=pose, half_size=[0.6, 0.35, 0.025])
    if with_visual:
        builder.add_box_visual(pose=pose, half_size=[0.6, 0.35, 0.025], material=[0.78, 0.72, 0.62, 1.0])
    return builder.build(name="calibration_table")


def urdf_mass_summary(urdf_path: Path, subtree_root: str = "vertical_link") -> dict:
    root = ET.parse(urdf_path).getroot()
    masses = {}
    children = {}
    for link in root.findall("link"):
        mass = link.find("inertial/mass")
        masses[link.get("name")] = 0.0 if mass is None else float(mass.get("value"))
    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        children.setdefault(parent, []).append(child)

    def descendants(name: str) -> list[str]:
        result = [name]
        for child in children.get(name, []):
            result.extend(descendants(child))
        return result

    subtree = descendants(subtree_root)
    return {
        "total_mass_kg": float(sum(masses.values())),
        "lifted_subtree_root": subtree_root,
        "lifted_subtree_mass_kg": float(sum(masses[name] for name in subtree)),
        "largest_links": [
            {"link": name, "mass_kg": mass}
            for name, mass in sorted(masses.items(), key=lambda item: item[1], reverse=True)[:8]
        ],
    }


def parse_joint_metadata(urdf_path: Path) -> dict[str, JointMetadata]:
    root = ET.parse(urdf_path).getroot()
    children_by_link: dict[str, list[str]] = {}
    joints = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        children_by_link.setdefault(parent, []).append(child)
        joints[joint.get("name")] = joint

    def descendants(link_name: str) -> tuple[str, ...]:
        result = [link_name]
        for child_name in children_by_link.get(link_name, []):
            result.extend(descendants(child_name))
        return tuple(result)

    result = {}
    for name, joint in joints.items():
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        axis_element = joint.find("axis")
        axis = tuple(float(value) for value in (
            axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0"
        ).split())
        result[name] = JointMetadata(
            name=name,
            joint_type=joint.get("type"),
            parent=parent,
            child=child,
            axis=axis,
            descendants=descendants(child),
        )
    return result


def audit_urdf(urdf_path: Path) -> dict:
    root = ET.parse(urdf_path).getroot()
    links = root.findall("link")
    joints = root.findall("joint")
    link_names = [link.get("name") for link in links]
    child_names = [joint.find("child").get("link") for joint in joints]
    issues: list[str] = []
    warnings: list[str] = []

    if len(link_names) != len(set(link_names)):
        issues.append("URDF contains duplicate link names")
    joint_names = [joint.get("name") for joint in joints]
    if len(joint_names) != len(set(joint_names)):
        issues.append("URDF contains duplicate joint names")
    duplicate_children = sorted({name for name in child_names if child_names.count(name) > 1})
    if duplicate_children:
        issues.append(f"Links with multiple parent joints: {duplicate_children}")
    roots = sorted(set(link_names) - set(child_names))
    if len(roots) != 1:
        issues.append(f"Expected one root link, found: {roots}")

    joint_records = []
    for joint in joints:
        if joint.get("type") == "fixed":
            continue
        axis_element = joint.find("axis")
        axis = np.asarray(
            [float(value) for value in (
                axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0"
            ).split()],
            dtype=float,
        )
        axis_norm = float(np.linalg.norm(axis))
        limit = joint.find("limit")
        record = {
            "name": joint.get("name"),
            "type": joint.get("type"),
            "axis": axis.tolist(),
            "axis_norm": axis_norm,
            "limit": None,
        }
        if not np.isclose(axis_norm, 1.0):
            issues.append(f"Non-unit axis: {joint.get('name')} norm={axis_norm}")
        if limit is None:
            issues.append(f"Active joint has no limit: {joint.get('name')}")
        else:
            values = {key: float(limit.get(key)) for key in ("lower", "upper", "effort", "velocity")}
            record["limit"] = values
            if values["lower"] >= values["upper"]:
                issues.append(f"Invalid position limits: {joint.get('name')}")
            if values["effort"] <= 0 or values["velocity"] <= 0:
                issues.append(f"Non-positive effort/velocity limit: {joint.get('name')}")
        joint_records.append(record)

    inertia_records = []
    nonzero_masses: dict[float, list[str]] = {}
    for link in links:
        mass_element = link.find("inertial/mass")
        inertia_element = link.find("inertial/inertia")
        if mass_element is None or inertia_element is None:
            issues.append(f"Missing inertial data: {link.get('name')}")
            continue
        mass = float(mass_element.get("value"))
        if mass < 0:
            issues.append(f"Negative mass: {link.get('name')}={mass}")
        if mass > 0:
            nonzero_masses.setdefault(mass, []).append(link.get("name"))
        inertia = np.asarray(
            [
                [float(inertia_element.get("ixx")), float(inertia_element.get("ixy")), float(inertia_element.get("ixz"))],
                [float(inertia_element.get("ixy")), float(inertia_element.get("iyy")), float(inertia_element.get("iyz"))],
                [float(inertia_element.get("ixz")), float(inertia_element.get("iyz")), float(inertia_element.get("izz"))],
            ]
        )
        eigenvalues = np.linalg.eigvalsh(inertia)
        positive = bool(np.all(eigenvalues > 0)) if mass > 0 else bool(np.all(eigenvalues >= 0))
        triangle = bool(eigenvalues[0] + eigenvalues[1] >= eigenvalues[2] - 1e-12)
        if not positive:
            issues.append(f"Non-positive inertia: {link.get('name')} eig={eigenvalues.tolist()}")
        if not triangle:
            issues.append(f"Inertia triangle inequality failed: {link.get('name')}")
        inertia_records.append(
            {
                "link": link.get("name"),
                "mass_kg": mass,
                "principal_inertia_kg_m2": eigenvalues.tolist(),
                "positive": positive,
                "triangle_inequality": triangle,
            }
        )

    for mass, names in nonzero_masses.items():
        if len(names) >= 3:
            warnings.append(f"Repeated exact mass {mass:.12g} kg on {len(names)} links: {names}")

    return {
        "passed": not issues,
        "issues": issues,
        "warnings": warnings,
        "tree": {
            "link_count": len(links),
            "joint_count": len(joints),
            "root_links": roots,
            "active_joint_count": len(joint_records),
        },
        "joints": joint_records,
        "inertias": inertia_records,
    }


def print_urdf_audit(audit: dict):
    tree = audit["tree"]
    print("\nURDF 数值审计：")
    print(
        f"  links={tree['link_count']}  joints={tree['joint_count']}  "
        f"active={tree['active_joint_count']}  root={tree['root_links']}"
    )
    print(f"  数值门禁：{'PASS' if audit['passed'] else 'FAIL'}")
    for issue in audit["issues"]:
        print(f"  ERROR: {issue}")
    for warning in audit["warnings"]:
        print(f"  WARNING: {warning}")


def write_json_report(path: Path, report: dict):
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(f"\n报告已保存：{destination}")


def prompt_human_review(review: dict) -> dict:
    try:
        while True:
            verdict = input("\n人工验收结论 [pass/fail/unreviewed]：").strip().lower() or "unreviewed"
            if verdict in ("pass", "fail", "unreviewed"):
                break
            print("请输入 pass、fail 或 unreviewed。")
        notes = input("验收备注（可留空）：").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n未写入交互式验收结论，保持原值。")
        return review
    result = dict(review)
    result["verdict"] = verdict
    if notes:
        result["notes"] = notes
    result["reviewed_at"] = dt.datetime.now().astimezone().isoformat()
    return result


def pose_from_xyz_rpy(xyz: str | None, rpy: str | None) -> sapien.Pose:
    p = [float(value) for value in (xyz or "0 0 0").split()]
    angles = [float(value) for value in (rpy or "0 0 0").split()]
    return sapien.Pose(p, t3d.euler.euler2quat(*angles))


def build_collision_proxies(scene: sapien.Scene, urdf_path: Path, articulation) -> list[CollisionProxy]:
    root = ET.parse(urdf_path).getroot()
    link_names = {link.get_name() for link in articulation.get_links()}
    material = sapien.render.RenderMaterial(base_color=[1.0, 0.05, 0.05, 0.28])
    proxies: list[CollisionProxy] = []

    for link_xml in root.findall("link"):
        link_name = link_xml.get("name")
        if link_name not in link_names:
            continue
        for index, collision in enumerate(link_xml.findall("collision")):
            origin = collision.find("origin")
            local_pose = pose_from_xyz_rpy(
                None if origin is None else origin.get("xyz"),
                None if origin is None else origin.get("rpy"),
            )
            geometry = collision.find("geometry")
            if geometry is None:
                continue
            builder = scene.create_actor_builder()
            mesh = geometry.find("mesh")
            box = geometry.find("box")
            cylinder = geometry.find("cylinder")
            sphere = geometry.find("sphere")
            if mesh is not None:
                filename = mesh.get("filename")
                if filename.startswith("package://"):
                    raise ValueError(f"碰撞可视化不支持未解析的 package URL：{filename}")
                mesh_path = (urdf_path.parent / filename).resolve()
                scale = tuple(float(v) for v in mesh.get("scale", "1 1 1").split())
                builder.add_visual_from_file(str(mesh_path), scale=scale, material=material)
            elif box is not None:
                size = np.asarray([float(v) for v in box.get("size").split()])
                builder.add_box_visual(half_size=(size / 2).tolist(), material=material)
            elif cylinder is not None:
                builder.add_cylinder_visual(
                    radius=float(cylinder.get("radius")),
                    half_length=float(cylinder.get("length")) / 2,
                    material=material,
                )
            elif sphere is not None:
                builder.add_sphere_visual(radius=float(sphere.get("radius")), material=material)
            else:
                continue
            proxy = builder.build_kinematic(name=f"collision_proxy::{link_name}::{index}")
            proxies.append(CollisionProxy(link_name, local_pose, proxy))
    return proxies


def update_collision_proxies(proxies: list[CollisionProxy], link_by_name: dict):
    for proxy in proxies:
        proxy.entity.set_pose(component_pose(link_by_name[proxy.link_name]) * proxy.local_pose)


def component_pose(component) -> sapien.Pose:
    """Use SAPIEN's unambiguous entity pose API with compatibility fallback."""
    getter = getattr(component, "get_entity_pose", None)
    return getter() if getter is not None else component.get_pose()


def build_joint_frame_gizmo(
    scene: sapien.Scene,
    metadata: JointMetadata,
    *,
    length: float,
    radius: float,
) -> sapien.Entity:
    """Build a kinematic XYZ frame and a thicker yellow positive motion axis."""
    if length <= 0 or radius <= 0:
        raise ValueError("关节坐标轴长度和半径必须大于 0。")
    axis = np.asarray(metadata.axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if not np.isclose(norm, 1.0):
        raise ValueError(f"关节 {metadata.name} 的 axis 不是单位向量：{metadata.axis}")

    colors = (
        sapien.render.RenderMaterial(base_color=[1.0, 0.05, 0.05, 1.0]),
        sapien.render.RenderMaterial(base_color=[0.05, 1.0, 0.05, 1.0]),
        sapien.render.RenderMaterial(base_color=[0.05, 0.25, 1.0, 1.0]),
    )
    motion_material = sapien.render.RenderMaterial(base_color=[1.0, 0.85, 0.0, 1.0])
    origin_material = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0])
    builder = scene.create_actor_builder()

    # Boxes avoid relying on renderer-specific cylinder-axis conventions.
    for index, material in enumerate(colors):
        center = np.zeros(3)
        center[index] = length / 2
        half_size = np.full(3, radius)
        half_size[index] = length / 2
        builder.add_box_visual(
            pose=sapien.Pose(center.tolist()),
            half_size=half_size.tolist(),
            material=material,
        )
        tip = np.zeros(3)
        tip[index] = length
        builder.add_sphere_visual(
            pose=sapien.Pose(tip.tolist()),
            radius=radius * 2.2,
            material=material,
        )

    motion_center = axis * length * 0.6
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(helper, axis))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    local_y = np.cross(helper, axis)
    local_y /= np.linalg.norm(local_y)
    local_z = np.cross(axis, local_y)
    rotation = np.column_stack((axis, local_y, local_z))
    motion_pose = sapien.Pose(
        motion_center.tolist(),
        t3d.quaternions.mat2quat(rotation),
    )
    builder.add_box_visual(
        pose=motion_pose,
        half_size=[length * 0.6, radius * 1.7, radius * 1.7],
        material=motion_material,
    )
    builder.add_sphere_visual(
        pose=sapien.Pose((axis * length * 1.2).tolist()),
        radius=radius * 3.2,
        material=motion_material,
    )
    builder.add_sphere_visual(radius=radius * 2.8, material=origin_material)
    return builder.build_kinematic(name=f"joint_frame::{metadata.name}")


def build_link_markers(
    scene: sapien.Scene,
    metadata: JointMetadata,
    *,
    radius: float,
) -> list[LinkMarker]:
    colors = {
        "parent": [0.65, 0.15, 0.85, 1.0],
        "child": [0.0, 0.95, 0.95, 1.0],
        "descendant": [1.0, 0.45, 0.05, 1.0],
    }
    markers = []
    assignments = [(metadata.parent, "parent"), (metadata.child, "child")]
    assignments.extend((name, "descendant") for name in metadata.descendants if name != metadata.child)
    for link_name, role in assignments:
        builder = scene.create_actor_builder()
        material = sapien.render.RenderMaterial(base_color=colors[role])
        scale = 3.2 if role in ("parent", "child") else 2.0
        builder.add_sphere_visual(radius=radius * scale, material=material)
        entity = builder.build_kinematic(name=f"link_marker::{role}::{link_name}")
        markers.append(LinkMarker(link_name=link_name, role=role, entity=entity))
    return markers


def update_link_markers(markers: list[LinkMarker], link_by_name: dict):
    for marker in markers:
        marker.entity.set_pose(component_pose(link_by_name[marker.link_name]))


def pose_record(pose: sapien.Pose) -> dict:
    return {"position": np.asarray(pose.p, dtype=float).tolist(), "quaternion_wxyz": np.asarray(pose.q, dtype=float).tolist()}


def pose_delta(current: sapien.Pose, baseline: sapien.Pose) -> dict:
    current_p = np.asarray(current.p, dtype=float)
    baseline_p = np.asarray(baseline.p, dtype=float)
    current_q = np.asarray(current.q, dtype=float)
    baseline_q = np.asarray(baseline.q, dtype=float)
    current_q /= np.linalg.norm(current_q)
    baseline_q /= np.linalg.norm(baseline_q)
    angle = 2 * np.arccos(np.clip(abs(float(np.dot(current_q, baseline_q))), 0.0, 1.0))
    return {
        "translation_m": (current_p - baseline_p).tolist(),
        "translation_norm_m": float(np.linalg.norm(current_p - baseline_p)),
        "rotation_deg": float(np.degrees(angle)),
    }


def capture_joint_sample(
    value: float,
    unit: str,
    inspected_joint,
    metadata: JointMetadata,
    link_by_name: dict,
    contacts: list[dict],
    baseline_poses: dict[str, sapien.Pose] | None,
) -> tuple[dict, dict[str, sapien.Pose]]:
    current_poses = {name: component_pose(link) for name, link in link_by_name.items()}
    if baseline_poses is None:
        baseline_poses = current_poses
    descendant_set = set(metadata.descendants)
    link_motion = {}
    for name, pose in current_poses.items():
        link_motion[name] = {
            "expected_to_move": name in descendant_set,
            "pose": pose_record(pose),
            "delta_from_first_sample": pose_delta(pose, baseline_poses[name]),
        }
    unexpected = [
        {"link": name, **record["delta_from_first_sample"]}
        for name, record in link_motion.items()
        if not record["expected_to_move"]
        and (
            record["delta_from_first_sample"]["translation_norm_m"] > 1e-5
            or record["delta_from_first_sample"]["rotation_deg"] > 1e-3
        )
    ]
    sample = {
        "joint": metadata.name,
        "value": float(value),
        "unit": unit,
        "joint_frame": pose_record(inspected_joint.get_global_pose()),
        "parent_link": metadata.parent,
        "child_link": metadata.child,
        "link_motion": link_motion,
        "unexpected_upstream_or_other_branch_motion": unexpected,
        "contacts": contacts,
    }
    return sample, baseline_poses


def print_joint_diagnostic(metadata: JointMetadata, reference: float | None):
    axis = np.asarray(metadata.axis)
    print("\n关节诊断：")
    print(f"  name       : {metadata.name}")
    print(f"  type       : {metadata.joint_type}")
    print(f"  parent     : {metadata.parent}（应保持在关节上游）")
    print(f"  child      : {metadata.child}（从这里开始随动）")
    print(f"  local axis : {list(metadata.axis)}")
    if reference is not None:
        print(f"  reference  : {reference:.6f} rad/m")
        print(f"  建议对比   : {reference-0.1:.6f} 与 {reference+0.1:.6f} rad/m")
    print(f"  随动 Link  : {', '.join(metadata.descendants)}")
    print("  Viewer 图例: X=红，Y=绿，Z=蓝，白球=关节原点，黄色粗轴/大球=正运动轴。")
    if metadata.joint_type in ("revolute", "continuous"):
        print(f"  正方向     : q 增大时按右手绕黄色轴旋转（axis={axis.tolist()}）。")
    elif metadata.joint_type == "prismatic":
        print(f"  正方向     : q 增大时沿黄色轴平移（axis={axis.tolist()}）。")


def parse_joint_assignments(values: list[str]) -> dict[str, float]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"关节设置必须是 NAME=RAD：{value}")
        name, angle = value.split("=", 1)
        result[name.strip()] = float(angle)
    return result


def entity_name(body) -> str:
    entity = getattr(body, "entity", None)
    if entity is not None and getattr(entity, "name", ""):
        return entity.name
    return getattr(body, "name", body.__class__.__name__)


def contact_summary(scene: sapien.Scene, threshold: float) -> list[dict]:
    summary = []
    for contact in scene.get_contacts():
        impulses = []
        positions = []
        for point in contact.points:
            impulse = np.asarray(point.impulse, dtype=float)
            impulses.append(float(np.linalg.norm(impulse)))
            positions.append(np.asarray(point.position, dtype=float).tolist())
        total = float(sum(impulses))
        if total < threshold:
            continue
        summary.append(
            {
                "body_a": entity_name(contact.bodies[0]),
                "body_b": entity_name(contact.bodies[1]),
                "total_impulse": total,
                "max_point_impulse": max(impulses, default=0.0),
                "positions": positions,
            }
        )
    return sorted(summary, key=lambda item: item["total_impulse"], reverse=True)


def print_joint_table(articulation, joint_names: list[str]):
    qpos = articulation.get_qpos()
    print("\n活动关节（rad）：")
    for index, name in enumerate(joint_names):
        print(f"  {index:02d}  {name:<32} {qpos[index]: .6f}")


def target_errors(articulation, joint_names: list[str], targets: dict[str, float]) -> list[dict]:
    qpos = articulation.get_qpos()
    result = []
    for name, target in targets.items():
        actual = float(qpos[joint_names.index(name)])
        result.append(
            {
                "joint": name,
                "target": float(target),
                "actual": actual,
                "error": actual - float(target),
            }
        )
    return sorted(result, key=lambda item: abs(item["error"]), reverse=True)


def print_target_errors(errors: list[dict], threshold: float = 1e-4):
    visible = [item for item in errors if abs(item["error"]) >= threshold]
    print(f"\n目标跟踪误差（|error| >= {threshold:g} rad/m）：{len(visible)}")
    for item in visible:
        print(
            f"  {item['joint']:<32} target={item['target']: .6f}  "
            f"actual={item['actual']: .6f}  error={item['error']:+.6f}"
        )


def print_contacts(contacts: list[dict], label: str):
    print(f"\n[{label}] 有效接触数：{len(contacts)}")
    for item in contacts:
        print(
            f"  {item['body_a']} <-> {item['body_b']}  "
            f"总冲量={item['total_impulse']:.6g}  最大点冲量={item['max_point_impulse']:.6g}"
        )


def main():
    args = parse_args()
    started_at = dt.datetime.now().astimezone().isoformat()
    config_path = args.config.expanduser().resolve()
    adapter = AlohaMini2ProSapienAdapter(config_path.parent)
    urdf_path = adapter.urdf_path
    joint_metadata = parse_joint_metadata(urdf_path)
    audit = audit_urdf(urdf_path)
    print_urdf_audit(audit)
    review = {"verdict": args.verdict, "operator": args.operator, "notes": args.notes}
    if args.audit_only:
        if args.prompt_verdict:
            review = prompt_human_review(review)
        report = {
            "schema_version": 2,
            "kind": "alohamini2pro_urdf_audit",
            "started_at": started_at,
            "urdf": str(urdf_path),
            "audit": audit,
            "human_review": review,
        }
        if args.report_json:
            write_json_report(args.report_json, report)
        if not audit["passed"]:
            raise SystemExit(1)
        return
    if args.inspect_joint and args.sweep and args.inspect_joint != args.sweep[0]:
        raise ValueError("--inspect-joint 与 --sweep 必须选择同一个关节。")
    inspected_joint_name = args.inspect_joint or (args.sweep[0] if args.sweep else None)
    if inspected_joint_name is not None and inspected_joint_name not in joint_metadata:
        raise ValueError(f"URDF 中不存在关节：{inspected_joint_name}")
    with_viewer = not args.no_viewer
    if args.show_collision and not with_viewer:
        raise ValueError("--show-collision 需要 Viewer，不能与 --no-viewer 同时使用。")
    engine, renderer, scene, viewer = make_scene(with_viewer, args.timestep)
    _ = engine, renderer  # Keep renderer and engine alive for SAPIEN.
    add_table(scene, with_visual=with_viewer)

    articulation = adapter.load(
        scene,
        physics_only=not with_viewer,
        apply_srdf=not args.ignore_srdf,
    )
    joint_names = adapter.joint_names
    targets = adapter.initial_qpos
    targets.update(parse_joint_assignments(args.set_joint))
    adapter.set_joint_positions(targets, teleport=True)

    inspected_joint = None
    joint_frame_gizmo = None
    link_markers: list[LinkMarker] = []
    if inspected_joint_name is not None:
        metadata = joint_metadata[inspected_joint_name]
        reference = targets.get(inspected_joint_name)
        print_joint_diagnostic(metadata, reference)
        inspected_joint = articulation.find_joint_by_name(inspected_joint_name)
        if inspected_joint is None:
            raise RuntimeError(f"SAPIEN 未加载关节：{inspected_joint_name}")
        if with_viewer:
            joint_frame_gizmo = build_joint_frame_gizmo(
                scene,
                metadata,
                length=args.frame_axis_length,
                radius=args.frame_axis_radius,
            )
            joint_frame_gizmo.set_pose(inspected_joint.get_global_pose())

    link_by_name = {link.get_name(): link for link in articulation.get_links()}
    if inspected_joint_name is not None and with_viewer:
        link_markers = build_link_markers(
            scene,
            joint_metadata[inspected_joint_name],
            radius=args.frame_axis_radius,
        )
        update_link_markers(link_markers, link_by_name)
    proxies = build_collision_proxies(scene, urdf_path, articulation) if args.show_collision else []
    update_collision_proxies(proxies, link_by_name)

    if viewer is not None:
        viewer.set_camera_xyz(args.camera_x, args.camera_y, args.camera_z)
        viewer.set_camera_rpy(0.0, -0.72, 2.45)

    for _ in range(max(0, args.settle_steps)):
        adapter.step(scene, gravity_compensation=args.gravity_compensation)
        if joint_frame_gizmo is not None:
            joint_frame_gizmo.set_pose(inspected_joint.get_global_pose())
            update_link_markers(link_markers, link_by_name)
        if viewer is not None:
            update_collision_proxies(proxies, link_by_name)
            scene.update_render()
            viewer.render()

    print(f"URDF：{urdf_path}")
    mass_summary = urdf_mass_summary(urdf_path)
    print(
        f"URDF 总质量：{mass_summary['total_mass_kg']:.3f} kg；"
        f"升降轴负载子树：{mass_summary['lifted_subtree_mass_kg']:.3f} kg"
    )
    print(f"重力补偿：{'开启' if args.gravity_compensation else '关闭'}")
    print(f"root pose：p={articulation.get_root_pose().p.tolist()} q={articulation.get_root_pose().q.tolist()}")
    print_joint_table(articulation, joint_names)
    initial_errors = adapter.target_errors(targets)
    print_target_errors(initial_errors)
    contacts = contact_summary(scene, args.contact_threshold)
    print_contacts(contacts, "首帧静置后")

    if args.list_joints:
        if viewer is not None:
            viewer.close()
        return

    sweep_records = []
    sweep_baseline_poses = None
    if args.sweep:
        name, start, end, steps = args.sweep
        if name not in joint_names:
            raise ValueError(f"未知活动关节：{name}")
        steps = int(steps)
        if steps < 2:
            raise ValueError("扫描 STEPS 至少为 2。")
        for value in np.linspace(float(start), float(end), steps):
            adapter.set_joint_positions({name: float(value)}, teleport=True)
            begin = time.monotonic()
            while time.monotonic() - begin < args.hold_seconds:
                adapter.step(scene, gravity_compensation=args.gravity_compensation)
                if joint_frame_gizmo is not None:
                    joint_frame_gizmo.set_pose(inspected_joint.get_global_pose())
                    update_link_markers(link_markers, link_by_name)
                update_collision_proxies(proxies, link_by_name)
                if viewer is not None:
                    scene.update_render()
                    viewer.render()
                else:
                    time.sleep(args.timestep)
            stage_contacts = contact_summary(scene, args.contact_threshold)
            if inspected_joint is not None:
                child_link = inspected_joint.get_child_link()
                print(
                    f"\n[关节采样] {name}={value:.6f} rad/m  "
                    f"joint_origin={inspected_joint.get_global_pose().p.tolist()}  "
                    f"child_origin={component_pose(child_link).p.tolist()}"
                )
            unit = "m" if joint_metadata[name].joint_type == "prismatic" else "rad"
            print_contacts(stage_contacts, f"{name}={value:.6f} {unit}")
            sample, sweep_baseline_poses = capture_joint_sample(
                float(value),
                unit,
                inspected_joint,
                joint_metadata[name],
                link_by_name,
                stage_contacts,
                sweep_baseline_poses,
            )
            unexpected = sample["unexpected_upstream_or_other_branch_motion"]
            print(f"  非随动分支异常位移：{len(unexpected)}")
            for item in unexpected[:5]:
                print(
                    f"    {item['link']}: translation={item['translation_norm_m']:.6g} m  "
                    f"rotation={item['rotation_deg']:.6g} deg"
                )
            sweep_records.append(sample)
    else:
        start_time = time.monotonic()
        try:
            while True:
                if viewer is not None and viewer.closed:
                    break
                if args.duration > 0 and time.monotonic() - start_time >= args.duration:
                    break
                adapter.step(scene, gravity_compensation=args.gravity_compensation)
                if joint_frame_gizmo is not None:
                    joint_frame_gizmo.set_pose(inspected_joint.get_global_pose())
                    update_link_markers(link_markers, link_by_name)
                update_collision_proxies(proxies, link_by_name)
                if viewer is not None:
                    scene.update_render()
                    viewer.render()
                else:
                    if args.duration <= 0:
                        break
                    time.sleep(args.timestep)
        except KeyboardInterrupt:
            pass

    final_contacts = contact_summary(scene, args.contact_threshold)
    print_contacts(final_contacts, "结束")
    if args.prompt_verdict:
        review = prompt_human_review(review)
    if args.report_json:
        inspected_metadata = None
        if inspected_joint_name is not None:
            metadata = joint_metadata[inspected_joint_name]
            inspected_metadata = {
                "name": metadata.name,
                "type": metadata.joint_type,
                "parent": metadata.parent,
                "child": metadata.child,
                "axis": list(metadata.axis),
                "descendants": list(metadata.descendants),
                "reference": targets.get(inspected_joint_name),
            }
        report = {
            "schema_version": 2,
            "kind": "alohamini2pro_calibration_evidence",
            "started_at": started_at,
            "finished_at": dt.datetime.now().astimezone().isoformat(),
            "urdf": str(urdf_path),
            "audit": audit,
            "mass_summary": mass_summary,
            "gravity_compensation": args.gravity_compensation,
            "srdf_applied": not args.ignore_srdf,
            "joint_names": joint_names,
            "qpos": articulation.get_qpos().tolist(),
            "target_errors": adapter.target_errors(targets),
            "contacts": final_contacts,
            "inspected_joint": inspected_metadata,
            "sweep": sweep_records,
            "human_review": review,
        }
        write_json_report(args.report_json, report)
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
