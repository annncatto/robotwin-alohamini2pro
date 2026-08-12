#!/usr/bin/env python3
"""Measure the AlohaMini2Pro fingertip grasp center without cuRobo.

The fixture places a known cylinder at the TCP predicted by config.yml, scans
one gripper joint from open to closed, and records which robot links actually
touch the cylinder.  A TCP estimate is emitted only when both Fixed_Jaw and
Moving_Jaw contact the gauge; camera-only contact is explicitly a failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import sapien
import trimesh
import transforms3d as t3d
import yaml
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from assets.embodiments.alohamini2pro.sapien_adapter import (  # noqa: E402
    AlohaMini2ProSapienAdapter,
)
from script.check_alohamini_urdf import (  # noqa: E402
    add_table,
    build_collision_proxies,
    component_pose,
    make_scene,
    update_collision_proxies,
)


DEFAULT_ASSET = REPO_ROOT / "assets/embodiments/alohamini2pro"
DEFAULT_REPORT = Path("/tmp/alohamini_gripper_calibration.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "AlohaMini2Pro 双指接触/TCP 校准：放置已知圆柱，扫描夹爪角度，"
            "输出 Fixed_Jaw、Moving_Jaw、camera 接触和双指中点。"
        )
    )
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--diameter-mm", type=float, default=20.0)
    parser.add_argument("--cylinder-length-mm", type=float, default=80.0)
    parser.add_argument(
        "--cylinder-axis",
        choices=("x", "y", "z"),
        default="y",
        help="圆柱轴在 Fixed_Jaw 局部坐标中的方向；两指沿 +Z 伸出、沿 X 闭合，默认 y。",
    )
    parser.add_argument(
        "--tcp-fixed-mm",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="高级选项：直接指定圆柱中心的 Fixed_Jaw 局部坐标，覆盖相切夹具参数。",
    )
    parser.add_argument(
        "--fixed-inner-x-mm",
        type=float,
        default=-14.0,
        help="固定指视觉内侧夹持面在 Fixed_Jaw X 的位置；网格测量默认 -14 mm。",
    )
    parser.add_argument("--grasp-depth-mm", type=float, default=70.0, help="沿指腹 +Z 的抓取深度。")
    parser.add_argument("--gauge-y-mm", type=float, default=0.0, help="圆柱中心的 Fixed_Jaw Y。")
    parser.add_argument(
        "--use-config-tcp",
        action="store_true",
        help="改用当前 config.yml 预测 TCP 作为圆柱中心（当前矩阵未校准，默认不使用）。",
    )
    parser.add_argument(
        "--tcp-adjust-mm",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"),
        help="相对 config.yml 预测 TCP 的 Fixed_Jaw 局部偏移。",
    )
    parser.add_argument(
        "--angles",
        nargs="+",
        type=float,
        default=(-1.0, -0.75, -0.5, -0.25, 0.0, 0.15, 0.30),
        help="按给定顺序扫描夹爪关节角；默认从打开到闭合。",
    )
    parser.add_argument("--wrist-roll", type=float, default=0.0)
    parser.add_argument("--settle-steps", type=int, default=150)
    parser.add_argument("--timestep", type=float, default=1 / 250)
    parser.add_argument("--contact-threshold", type=float, default=1e-6)
    parser.add_argument(
        "--visual-surface-tolerance-mm",
        type=float,
        default=3.0,
        help="接触点到对应视觉 STL 表面的最大允许距离；用于拒绝凸包假接触。",
    )
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--show-collision", action="store_true")
    parser.add_argument(
        "--show-config-tcp",
        action="store_true",
        help="额外显示旧 config.yml 预测 TCP（红色）；默认隐藏，避免与测量 TCP 混淆。",
    )
    parser.add_argument(
        "--keep-open",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="扫描后保持 Viewer，关闭窗口或 Ctrl+C 退出。",
    )
    parser.add_argument("--camera-x", type=float, default=0.55)
    parser.add_argument("--camera-y", type=float, default=0.20)
    parser.add_argument("--camera-z", type=float, default=1.25)
    parser.add_argument(
        "--save-views-dir",
        type=Path,
        default=None,
        help=(
            "为每个扫描角保存 Fixed_Jaw 坐标系下的正视、侧视、俯视 PNG；"
            "可配合 --no-viewer 进行不弹窗的离屏批量截图。"
        ),
    )
    parser.add_argument("--view-width", type=int, default=640)
    parser.add_argument("--view-height", type=int, default=480)
    parser.add_argument("--view-distance-m", type=float, default=0.24)
    return parser.parse_args()


def load_runtime_config(asset_dir: Path) -> dict:
    with (asset_dir / "config.yml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required = ("gripper_bias", "gripper_center_offset", "delta_matrix")
    missing = [name for name in required if name not in config]
    if missing:
        raise ValueError(f"config.yml 缺少 TCP 参数：{missing}")
    return config


def predicted_tcp_in_fixed_frame(config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return TCP coordinates in tool and Fixed_Jaw frames.

    robot.py places the end link at target + [0.12-bias, ...] while grasp pose
    generation places the virtual target 0.12 m behind the object. Therefore
    Fixed_Jaw->TCP in tool coordinates is [bias, 0, 0] - center_offset.
    """
    center_offset = np.asarray(config["gripper_center_offset"], dtype=float)
    tcp_tool = np.array([float(config["gripper_bias"]), 0.0, 0.0]) - center_offset
    delta = np.asarray(config["delta_matrix"], dtype=float)
    tcp_fixed = delta @ tcp_tool
    return tcp_tool, tcp_fixed


def axis_rotation(axis_name: str) -> np.ndarray:
    """SAPIEN cylinders use local X as their length axis."""
    target = {
        "x": np.array([1.0, 0.0, 0.0]),
        "y": np.array([0.0, 1.0, 0.0]),
        "z": np.array([0.0, 0.0, 1.0]),
    }[axis_name]
    source = np.array([1.0, 0.0, 0.0])
    if np.allclose(source, target):
        return np.eye(3)
    rotation_axis = np.cross(source, target)
    rotation_axis /= np.linalg.norm(rotation_axis)
    angle = float(np.arccos(np.clip(np.dot(source, target), -1.0, 1.0)))
    return t3d.axangles.axangle2mat(rotation_axis, angle)


def build_gauge(
    scene: sapien.Scene,
    world_pose: sapien.Pose,
    radius: float,
    half_length: float,
    with_visual: bool,
):
    builder = scene.create_actor_builder()
    builder.add_cylinder_collision(radius=radius, half_length=half_length)
    if with_visual:
        builder.add_cylinder_visual(
            radius=radius,
            half_length=half_length,
            material=[0.95, 0.72, 0.08, 1.0],
        )
    gauge = builder.build_kinematic(name="tcp_calibration_gauge")
    gauge.set_pose(world_pose)
    return gauge


def build_marker(scene: sapien.Scene, name: str, color: list[float], radius: float):
    builder = scene.create_actor_builder()
    builder.add_sphere_visual(radius=radius, material=color)
    return builder.build_kinematic(name=name)


def make_offscreen_scene(timestep: float):
    """Create a rendered SAPIEN scene without an interactive Viewer.

    Keeping the Viewer out of the scene prevents its selection/wireframe
    overlay from contaminating calibration evidence images.
    """
    engine = sapien.Engine()
    renderer = sapien.SapienRenderer()
    engine.set_renderer(renderer)
    scene = engine.create_scene(sapien.SceneConfig())
    scene.set_timestep(timestep)
    scene.default_physical_material = scene.create_physical_material(0.6, 0.5, 0.0)
    scene.add_ground(0.0)
    scene.set_ambient_light([0.55, 0.55, 0.55])
    scene.add_directional_light([0.2, 0.5, -1.0], [1.0, 1.0, 1.0], shadow=True)
    return engine, renderer, scene, None


def look_at_pose(position: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> sapien.Pose:
    """Build a SAPIEN camera pose (+X forward, +Y left, +Z up)."""
    forward = np.asarray(target, dtype=float) - np.asarray(position, dtype=float)
    forward /= np.linalg.norm(forward)
    up_hint = np.asarray(up_hint, dtype=float)
    up_hint /= np.linalg.norm(up_hint)
    left = np.cross(up_hint, forward)
    if np.linalg.norm(left) < 1e-8:
        raise ValueError("截图相机视线不能与 up_hint 平行。")
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    rotation = np.column_stack((forward, left, up))
    return sapien.Pose(position, t3d.quaternions.mat2quat(rotation))


def build_calibration_cameras(
    scene: sapien.Scene,
    fixed_pose: sapien.Pose,
    target_world: np.ndarray,
    width: int,
    height: int,
    distance: float,
) -> dict[str, sapien.render.RenderCameraComponent]:
    """Create reproducible orthogonal views expressed in Fixed_Jaw axes."""
    if width <= 0 or height <= 0 or distance <= 0:
        raise ValueError("截图宽、高和相机距离必须大于 0。")
    rotation = t3d.quaternions.quat2mat(np.asarray(fixed_pose.q, dtype=float))
    fixed_x, fixed_y, fixed_z = rotation[:, 0], rotation[:, 1], rotation[:, 2]
    definitions = {
        # Front looks along +Fixed_Jaw Y and shows its X-Z closing/depth plane.
        "front": (target_world - fixed_y * distance, fixed_z),
        # Side looks along -Fixed_Jaw X and shows its Y-Z plane.
        "side": (target_world + fixed_x * distance, fixed_z),
        # Top looks along -Fixed_Jaw Z toward the palm and shows its X-Y plane.
        "top": (target_world + fixed_z * distance, fixed_y),
    }
    cameras = {}
    for view_name, (position, up_hint) in definitions.items():
        camera = scene.add_camera(
            name=f"calibration_{view_name}",
            width=width,
            height=height,
            fovy=np.deg2rad(45.0),
            near=0.01,
            far=10.0,
        )
        camera.entity.set_pose(look_at_pose(position, target_world, up_hint))
        cameras[view_name] = camera
    return cameras


def angle_filename_token(angle: float) -> str:
    return f"{angle:+.4f}".replace("+", "p").replace("-", "m").replace(".", "p")


def save_calibration_views(
    scene: sapien.Scene,
    cameras: dict,
    destination: Path,
    side: str,
    diameter_mm: float,
    angle: float,
) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=True)
    scene.update_render()
    paths = {}
    stem = f"{side}_d{diameter_mm:g}mm_q{angle_filename_token(angle)}"
    for view_name, camera in cameras.items():
        camera.take_picture()
        rgba = camera.get_picture("Color")
        rgb = (np.asarray(rgba)[..., :3] * 255.0).clip(0, 255).astype(np.uint8)
        path = (destination / f"{stem}_{view_name}.png").resolve()
        Image.fromarray(rgb).save(path)
        paths[view_name] = str(path)
    return paths


def body_name(body) -> str:
    entity = getattr(body, "entity", None)
    if entity is not None and getattr(entity, "name", ""):
        return entity.name
    return getattr(body, "name", body.__class__.__name__)


def gauge_contacts(scene: sapien.Scene, side: str, threshold: float) -> dict:
    expected = {
        "fixed": f"{side}_Fixed_Jaw",
        "moving": f"{side}_Moving_Jaw",
        "camera": f"{side}_camera",
    }
    grouped = {role: [] for role in expected}
    other = []
    raw = []
    for contact in scene.get_contacts():
        names = [body_name(contact.bodies[0]), body_name(contact.bodies[1])]
        if "tcp_calibration_gauge" not in names:
            continue
        robot_name = names[1] if names[0] == "tcp_calibration_gauge" else names[0]
        points = []
        total_impulse = 0.0
        for point in contact.points:
            impulse = float(np.linalg.norm(np.asarray(point.impulse, dtype=float)))
            total_impulse += impulse
            points.append({
                "position_world": np.asarray(point.position, dtype=float).tolist(),
                "impulse": impulse,
            })
        if total_impulse < threshold:
            continue
        record = {"robot_body": robot_name, "total_impulse": total_impulse, "points": points}
        raw.append(record)
        matched = False
        for role, link_name in expected.items():
            if robot_name == link_name:
                # PhysX may return manifold support points with exactly zero
                # impulse. They are useful for raw diagnostics but must not be
                # averaged into the physical contact location.
                grouped[role].extend(
                    point["position_world"] for point in points if point["impulse"] >= threshold
                )
                matched = True
                break
        if not matched:
            other.append(record)
    return {"grouped_positions": grouped, "other": other, "raw": raw}


def mean_point(points: list[list[float]]) -> np.ndarray | None:
    return None if not points else np.mean(np.asarray(points, dtype=float), axis=0)


def transform_point_to_local(world_point: np.ndarray, frame_pose: sapien.Pose) -> np.ndarray:
    rotation = t3d.quaternions.quat2mat(np.asarray(frame_pose.q, dtype=float))
    return rotation.T @ (world_point - np.asarray(frame_pose.p, dtype=float))


def visual_surface_distance(world_point: np.ndarray, frame_pose: sapien.Pose, mesh: trimesh.Trimesh) -> float:
    local_point = transform_point_to_local(world_point, frame_pose)
    _, distances, _ = trimesh.proximity.closest_point_naive(mesh, [local_point])
    return float(distances[0])


def analyze_sample(
    angle: float,
    contacts: dict,
    fixed_pose: sapien.Pose,
    delta_matrix: np.ndarray,
    gauge_center_fixed: np.ndarray,
    gauge_radius: float,
    visual_meshes: dict[str, trimesh.Trimesh],
    link_poses: dict[str, sapien.Pose],
    visual_surface_tolerance: float,
) -> dict:
    grouped = contacts["grouped_positions"]
    fixed_point = mean_point(grouped["fixed"])
    moving_point = mean_point(grouped["moving"])
    camera_point = mean_point(grouped["camera"])
    fixed_local = None if fixed_point is None else transform_point_to_local(fixed_point, fixed_pose)
    moving_local = None if moving_point is None else transform_point_to_local(moving_point, fixed_pose)
    moving_link_local = (
        None
        if moving_point is None
        else transform_point_to_local(moving_point, link_poses["moving"])
    )
    both_links_contact = fixed_point is not None and moving_point is not None
    fixed_surface_distance = (
        None
        if fixed_point is None
        else visual_surface_distance(fixed_point, link_poses["fixed"], visual_meshes["fixed"])
    )
    moving_surface_distance = (
        None
        if moving_point is None
        else visual_surface_distance(moving_point, link_poses["moving"], visual_meshes["moving"])
    )
    contacts_match_visual = (
        both_links_contact
        and fixed_surface_distance <= visual_surface_tolerance
        and moving_surface_distance <= visual_surface_tolerance
    )
    opposite_sides = False
    side_separation = None
    contact_depth_error = None
    if both_links_contact:
        fixed_dx = float(fixed_local[0] - gauge_center_fixed[0])
        moving_dx = float(moving_local[0] - gauge_center_fixed[0])
        side_separation = abs(float(moving_local[0] - fixed_local[0]))
        contact_depth_error = max(
            abs(float(fixed_local[2] - gauge_center_fixed[2])),
            abs(float(moving_local[2] - gauge_center_fixed[2])),
        )
        opposite_sides = (
            fixed_dx * moving_dx < 0
            and side_separation >= gauge_radius
            and contact_depth_error <= gauge_radius * 0.85
        )
    result = {
        "gripper_angle_rad": float(angle),
        "fixed_jaw_contact": fixed_point is not None,
        "moving_jaw_contact": moving_point is not None,
        "camera_contact": camera_point is not None,
        "other_contacts": contacts["other"],
        "contacts": contacts["raw"],
        "both_jaw_links_contact": both_links_contact,
        "opposite_side_contact": opposite_sides,
        "contacts_match_visual_mesh": contacts_match_visual,
        "fixed_contact_visual_surface_distance_m": fixed_surface_distance,
        "moving_contact_visual_surface_distance_m": moving_surface_distance,
        "valid_two_finger_contact": opposite_sides and contacts_match_visual,
    }
    if fixed_point is not None:
        result["fixed_contact_mean_world"] = fixed_point.tolist()
        result["fixed_contact_mean_fixed_jaw"] = fixed_local.tolist()
    if moving_point is not None:
        result["moving_contact_mean_world"] = moving_point.tolist()
        result["moving_contact_mean_fixed_jaw"] = moving_local.tolist()
        result["moving_contact_mean_moving_jaw"] = moving_link_local.tolist()
    if camera_point is not None:
        result["camera_contact_mean_world"] = camera_point.tolist()
    if fixed_point is None or moving_point is None:
        result["failure_reason"] = "camera_only_or_incomplete_finger_contact"
        return result
    result["contact_x_separation_m"] = side_separation
    result["max_contact_depth_error_m"] = contact_depth_error
    if not opposite_sides:
        result["failure_reason"] = "jaw_links_touch_but_contacts_are_not_on_opposite_finger_pads"
        return result
    if not contacts_match_visual:
        result["failure_reason"] = "physx_contact_is_outside_visual_finger_surface"
        return result

    midpoint_world = (fixed_point + moving_point) / 2
    midpoint_fixed = transform_point_to_local(midpoint_world, fixed_pose)
    midpoint_tool = np.linalg.inv(delta_matrix) @ midpoint_fixed
    suggested_bias = float(midpoint_tool[0])
    suggested_offset = np.array([0.0, -midpoint_tool[1], -midpoint_tool[2]])
    result.update({
        "contact_midpoint_world": midpoint_world.tolist(),
        "tcp_fixed_jaw": midpoint_fixed.tolist(),
        "tcp_tool": midpoint_tool.tolist(),
        "suggested_gripper_bias": suggested_bias,
        "suggested_gripper_center_offset": suggested_offset.tolist(),
    })
    if camera_point is not None:
        result["failure_reason"] = "camera_contact_even_though_both_fingers_touch"
    return result


def step_scene(adapter, scene, steps: int, proxies, link_by_name, viewer):
    for _ in range(max(0, steps)):
        adapter.step(scene)
        if proxies:
            update_collision_proxies(proxies, link_by_name)
        if viewer is not None:
            scene.update_render()
            viewer.render()


def main() -> None:
    args = parse_args()
    if args.diameter_mm <= 0 or args.cylinder_length_mm <= 0:
        raise ValueError("圆柱直径和长度必须大于 0。")
    if args.show_collision and args.no_viewer:
        raise ValueError("--show-collision 不能与 --no-viewer 同时使用。")

    asset_dir = DEFAULT_ASSET
    runtime_config = load_runtime_config(asset_dir)
    tcp_tool, config_tcp_fixed = predicted_tcp_in_fixed_frame(runtime_config)
    if args.use_config_tcp:
        tcp_fixed = config_tcp_fixed.copy()
        placement_mode = "config_tcp"
    elif args.tcp_fixed_mm is not None:
        tcp_fixed = np.asarray(args.tcp_fixed_mm, dtype=float) / 1000.0
        placement_mode = "absolute_tcp_fixed"
    else:
        # A one-moving-jaw fixture starts tangent to the fixed inner pad. The
        # gauge center is one radius toward the moving jaw (+Fixed_Jaw X).
        tcp_fixed = np.array([
            (args.fixed_inner_x_mm + args.diameter_mm / 2.0) / 1000.0,
            args.gauge_y_mm / 1000.0,
            args.grasp_depth_mm / 1000.0,
        ])
        placement_mode = "tangent_to_fixed_inner_pad"
    tcp_fixed = tcp_fixed + np.asarray(args.tcp_adjust_mm, dtype=float) / 1000.0
    delta_matrix = np.asarray(runtime_config["delta_matrix"], dtype=float)
    configured_approach_axis_fixed = delta_matrix[:, 0]
    expected_approach_axis_fixed = np.array([0.0, 0.0, 1.0])
    delta_axis_alignment = float(np.dot(configured_approach_axis_fixed, expected_approach_axis_fixed))
    delta_axis_valid = delta_axis_alignment > 0.95
    # Preliminary right-handed mapping inferred from the supplied jaw meshes:
    # tool +X=Fixed +Z (finger direction), tool +Y=Fixed +X (closing direction),
    # tool +Z=Fixed +Y. It is evidence for review, not an automatic config edit.
    candidate_delta = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

    with_viewer = not args.no_viewer
    render_enabled = with_viewer or args.save_views_dir is not None
    if render_enabled and not with_viewer:
        engine, renderer, scene, viewer = make_offscreen_scene(args.timestep)
    else:
        engine, renderer, scene, viewer = make_scene(with_viewer, args.timestep)
    _ = engine, renderer
    add_table(scene, with_visual=render_enabled)
    adapter = AlohaMini2ProSapienAdapter(asset_dir)
    articulation = adapter.load(scene, physics_only=not render_enabled, apply_srdf=True)
    adapter.set_joint_positions(
        {
            f"{args.side}_wrist_roll": float(args.wrist_roll),
            f"{args.side}_gripper": float(args.angles[0]),
        },
        teleport=True,
    )
    link_by_name = {link.get_name(): link for link in articulation.get_links()}
    fixed_link = link_by_name[f"{args.side}_Fixed_Jaw"]
    moving_link = link_by_name[f"{args.side}_Moving_Jaw"]
    mesh_dir = asset_dir / "alohamini2pro_meshes"
    visual_meshes = {
        "fixed": trimesh.load_mesh(mesh_dir / f"{args.side}_Fixed_Jaw.STL", process=False),
        "moving": trimesh.load_mesh(mesh_dir / f"{args.side}_Moving_Jaw.STL", process=False),
    }
    fixed_pose = component_pose(fixed_link)

    local_rotation = axis_rotation(args.cylinder_axis)
    local_gauge_pose = sapien.Pose(tcp_fixed, t3d.quaternions.mat2quat(local_rotation))
    gauge_pose = fixed_pose * local_gauge_pose
    build_gauge(
        scene,
        gauge_pose,
        radius=args.diameter_mm / 2000.0,
        half_length=args.cylinder_length_mm / 2000.0,
        with_visual=render_enabled,
    )

    calibration_cameras = {}
    views_destination = None
    if args.save_views_dir is not None:
        views_destination = args.save_views_dir.expanduser().resolve()
        calibration_cameras = build_calibration_cameras(
            scene,
            fixed_pose,
            np.asarray(gauge_pose.p, dtype=float),
            args.view_width,
            args.view_height,
            args.view_distance_m,
        )

    predicted_marker = fixture_marker = measured_marker = fixed_origin_marker = None
    if render_enabled:
        fixed_origin_marker = build_marker(scene, "fixed_jaw_origin", [0.1, 0.4, 1.0, 1.0], 0.005)
        if args.show_config_tcp:
            predicted_marker = build_marker(scene, "config_predicted_tcp", [1.0, 0.1, 0.1, 1.0], 0.006)
        fixture_marker = build_marker(scene, "fixture_center", [1.0, 0.75, 0.05, 1.0], 0.004)
        measured_marker = build_marker(scene, "measured_tcp", [0.1, 1.0, 0.2, 1.0], 0.005)
        fixed_origin_marker.set_pose(fixed_pose)
        if predicted_marker is not None:
            predicted_marker.set_pose(fixed_pose * sapien.Pose(config_tcp_fixed))
        fixture_marker.set_pose(sapien.Pose(gauge_pose.p))
        measured_marker.set_pose(sapien.Pose([0.0, 0.0, -10.0]))

    proxies = (
        build_collision_proxies(scene, adapter.urdf_path, articulation)
        if args.show_collision else []
    )
    update_collision_proxies(proxies, link_by_name)
    if viewer is not None:
        viewer.set_camera_xyz(args.camera_x, args.camera_y, args.camera_z)
        viewer.set_camera_rpy(0.0, -0.65, 2.55)

    print("\nAlohaMini2Pro 夹爪 TCP 校准")
    print(f"  side={args.side}  diameter={args.diameter_mm:.1f} mm  axis={args.cylinder_axis}")
    print(f"  config 预测 tcp_tool={np.round(tcp_tool, 6).tolist()}")
    print(f"  圆柱中心 tcp_fixed={np.round(tcp_fixed, 6).tolist()}")
    print(
        "  delta 接近轴 Fixed_Jaw="
        f"{configured_approach_axis_fixed.tolist()}，期望约为 +Z；"
        f"校验={'PASS' if delta_axis_valid else 'FAIL'}"
    )
    marker_legend = "蓝=Fixed_Jaw 原点，黄=圆柱中心，绿=有效双指接触中点"
    if args.show_config_tcp:
        marker_legend += "，红=旧 config 预测 TCP"
    print(f"  标记：{marker_legend}")

    samples = []
    for angle in args.angles:
        adapter.set_joint_positions({f"{args.side}_gripper": float(angle)}, teleport=True)
        step_scene(adapter, scene, args.settle_steps, proxies, link_by_name, viewer)
        contacts = gauge_contacts(scene, args.side, args.contact_threshold)
        sample = analyze_sample(
            float(angle),
            contacts,
            component_pose(fixed_link),
            delta_matrix,
            tcp_fixed,
            args.diameter_mm / 2000.0,
            visual_meshes,
            {"fixed": component_pose(fixed_link), "moving": component_pose(moving_link)},
            args.visual_surface_tolerance_mm / 1000.0,
        )
        samples.append(sample)
        flags = (
            f"fixed={sample['fixed_jaw_contact']} "
            f"moving={sample['moving_jaw_contact']} "
            f"camera={sample['camera_contact']} "
            f"opposite={sample['opposite_side_contact']} "
            f"visual={sample['contacts_match_visual_mesh']}"
        )
        print(f"  q={angle:+.4f}  {flags}  valid={sample['valid_two_finger_contact']}")
        if "tcp_fixed_jaw" in sample:
            print(
                "    raw_contact_midpoint_fixed="
                + str(np.round(sample["tcp_fixed_jaw"], 6).tolist())
                + "  raw_midpoint_tool=" + str(np.round(sample["tcp_tool"], 6).tolist())
            )
            if measured_marker is not None:
                measured_marker.set_pose(sapien.Pose(sample["contact_midpoint_world"]))
        elif measured_marker is not None:
            measured_marker.set_pose(sapien.Pose([0.0, 0.0, -10.0]))
        if calibration_cameras:
            sample["view_images"] = save_calibration_views(
                scene,
                calibration_cameras,
                views_destination,
                args.side,
                args.diameter_mm,
                float(angle),
            )
            print(f"    三视图={sample['view_images']}")

    valid = [sample for sample in samples if sample["valid_two_finger_contact"] and not sample["camera_contact"]]
    aggregate = None
    if valid:
        tcp_fixed_values = np.asarray([sample["tcp_fixed_jaw"] for sample in valid])
        # A cylinder does not constrain its center along its own axis: contact
        # manifold points may occur anywhere along the long side.  Preserve
        # the fixture center on that unobservable axis instead of turning a
        # solver-dependent contact-point mean into a TCP offset suggestion.
        cylinder_axis_index = {"x": 0, "y": 1, "z": 2}[args.cylinder_axis]
        tcp_fixed_estimates = tcp_fixed_values.copy()
        tcp_fixed_estimates[:, cylinder_axis_index] = tcp_fixed[cylinder_axis_index]
        tcp_tool_values = (np.linalg.inv(delta_matrix) @ tcp_fixed_estimates.T).T
        mean_tool = tcp_tool_values.mean(axis=0)
        candidate_tool_values = (np.linalg.inv(candidate_delta) @ tcp_fixed_estimates.T).T
        candidate_mean_tool = candidate_tool_values.mean(axis=0)
        aggregate = {
            "valid_sample_count": len(valid),
            "raw_contact_midpoint_fixed_mean": tcp_fixed_values.mean(axis=0).tolist(),
            "raw_contact_midpoint_fixed_std": tcp_fixed_values.std(axis=0).tolist(),
            "tcp_fixed_estimate_mean": tcp_fixed_estimates.mean(axis=0).tolist(),
            "tcp_fixed_estimate_std": tcp_fixed_estimates.std(axis=0).tolist(),
            "unobservable_fixed_jaw_axis": args.cylinder_axis,
            "unobservable_axis_source": "fixture_gauge_center",
            "tcp_tool_mean": mean_tool.tolist(),
            "configured_delta_axis_valid": delta_axis_valid,
            "config_parameter_suggestion": (
                {
                    "gripper_bias": float(mean_tool[0]),
                    "gripper_center_offset": [0.0, float(-mean_tool[1]), float(-mean_tool[2])],
                }
                if delta_axis_valid else None
            ),
            "candidate_delta_preview": {
                "delta_matrix": candidate_delta.tolist(),
                "tcp_tool_mean": candidate_mean_tool.tolist(),
                "gripper_bias": float(candidate_mean_tool[0]),
                "gripper_center_offset": [
                    0.0,
                    float(-candidate_mean_tool[1]),
                    float(-candidate_mean_tool[2]),
                ],
                "warning": "仅供坐标轴人工确认，未自动写入 config.yml",
            },
        }
        print("\n有效双指样本汇总：")
        print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    else:
        print("\n没有得到无摄像头接触的双指样本；不会给出 TCP 参数建议。")

    display_sample = None
    if viewer is not None:
        # The input angle order is open -> closed. Hold the viewer at the first
        # valid two-pad contact, not at the final over-closed scan angle.
        display_angle = float(valid[0]["gripper_angle_rad"]) if valid else float(args.angles[0])
        adapter.set_joint_positions({f"{args.side}_gripper": display_angle}, teleport=True)
        step_scene(adapter, scene, args.settle_steps, proxies, link_by_name, viewer)
        display_contacts = gauge_contacts(scene, args.side, args.contact_threshold)
        display_sample = analyze_sample(
            display_angle,
            display_contacts,
            component_pose(fixed_link),
            delta_matrix,
            tcp_fixed,
            args.diameter_mm / 2000.0,
            visual_meshes,
            {"fixed": component_pose(fixed_link), "moving": component_pose(moving_link)},
            args.visual_surface_tolerance_mm / 1000.0,
        )
        if display_sample.get("valid_two_finger_contact") and measured_marker is not None:
            measured_marker.set_pose(sapien.Pose(display_sample["contact_midpoint_world"]))
        print(
            f"\nViewer 保持角度：q={display_angle:+.4f}，"
            f"valid={display_sample['valid_two_finger_contact']}，"
            f"camera={display_sample['camera_contact']}"
        )

    report = {
        "schema_version": 1,
        "kind": "alohamini2pro_gripper_tcp_calibration",
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "asset": str(asset_dir),
        "side": args.side,
        "fixture": {
            "diameter_mm": args.diameter_mm,
            "length_mm": args.cylinder_length_mm,
            "axis_in_fixed_jaw": args.cylinder_axis,
            "tcp_adjust_mm": list(args.tcp_adjust_mm),
            "tcp_fixed_mm": None if args.tcp_fixed_mm is None else list(args.tcp_fixed_mm),
            "use_config_tcp": args.use_config_tcp,
            "placement_mode": placement_mode,
            "fixed_inner_x_mm": args.fixed_inner_x_mm,
            "grasp_depth_mm": args.grasp_depth_mm,
            "gauge_y_mm": args.gauge_y_mm,
            "visual_surface_tolerance_mm": args.visual_surface_tolerance_mm,
            "gauge_center_fixed_jaw": tcp_fixed.tolist(),
        },
        "wrist_roll_rad": args.wrist_roll,
        "config_prediction": {
            "tcp_tool": tcp_tool.tolist(),
            "tcp_fixed_jaw": predicted_tcp_in_fixed_frame(runtime_config)[1].tolist(),
        },
        "delta_axis_check": {
            "configured_approach_axis_fixed_jaw": configured_approach_axis_fixed.tolist(),
            "expected_approach_axis_fixed_jaw": expected_approach_axis_fixed.tolist(),
            "alignment": delta_axis_alignment,
            "passed": delta_axis_valid,
            "candidate_delta_matrix": candidate_delta.tolist(),
        },
        "samples": samples,
        "aggregate": aggregate,
        "viewer_display_sample": display_sample,
        "view_capture": {
            "enabled": bool(calibration_cameras),
            "directory": None if views_destination is None else str(views_destination),
            "width": args.view_width,
            "height": args.view_height,
            "distance_m": args.view_distance_m,
            "frame": "Fixed_Jaw",
            "definitions": {
                "front": "look along +Fixed_Jaw Y; image plane X-Z",
                "side": "look along -Fixed_Jaw X; image plane Y-Z",
                "top": "look along -Fixed_Jaw Z; image plane X-Y",
            },
        },
    }
    destination = args.report_json.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(f"\n报告已保存：{destination}")

    if viewer is not None and args.keep_open:
        print("关闭 Viewer 或按 Ctrl+C 退出。")
        try:
            while not viewer.closed:
                adapter.step(scene)
                update_collision_proxies(proxies, link_by_name)
                scene.update_render()
                viewer.render()
        except KeyboardInterrupt:
            pass
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
