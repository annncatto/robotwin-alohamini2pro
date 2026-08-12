#!/usr/bin/env python3
"""Export one independently loadable AlohaMini2Pro arm from the full URDF."""

from __future__ import annotations

import argparse
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = REPO_ROOT / "assets" / "embodiments" / "alohamini2pro"
DEFAULT_SOURCE = ASSET_DIR / "urdf" / "alohamini2pro.urdf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def descendants(root: ET.Element, root_link: str) -> tuple[set[str], list[ET.Element]]:
    joints_by_parent: dict[str, list[ET.Element]] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        if parent is not None:
            joints_by_parent.setdefault(parent.get("link"), []).append(joint)

    links = {root_link}
    selected_joints: list[ET.Element] = []
    stack = [root_link]
    while stack:
        parent_name = stack.pop()
        for joint in joints_by_parent.get(parent_name, []):
            child_name = joint.find("child").get("link")
            if child_name in links:
                raise RuntimeError(f"Cycle or duplicate child found at {child_name}")
            links.add(child_name)
            selected_joints.append(joint)
            stack.append(child_name)
    return links, selected_joints


def calibrated_limits(side: str) -> dict[str, tuple[float, float]]:
    path = ASSET_DIR / "config" / f"hardware_joint_map_{side}.yaml"
    with path.open(encoding="utf-8") as file:
        mapping = yaml.safe_load(file)

    result: dict[str, tuple[float, float]] = {}
    names = {
        "shoulder_pan": f"{side}_shoulder_pan",
        "shoulder_lift": f"{side}_shoulder_lift",
        "elbow_flex": f"{side}_elbow_flex",
        "wrist_flex": f"{side}_wrist_flex",
        "wrist_yaw": f"{side}_wrist_yaw_joint",
    }
    for short_name, urdf_name in names.items():
        entry = mapping["joints"][short_name]
        lower = entry.get("safe_q_min_rad")
        upper = entry.get("safe_q_max_rad")
        if lower is not None and upper is not None:
            result[urdf_name] = (float(lower), float(upper))

    # The measured wrist roll covers one complete revolution.  Keep it as a
    # bounded revolute joint because constrained cuRobo planning rejects a
    # URDF continuous joint.
    result[f"{side}_wrist_roll"] = (-math.pi, math.pi)
    # Temporarily accepted 1:1 mapping: q_closed=0.32 and 1384 encoder ticks
    # to maximum open at 4096 ticks/revolution.
    result[f"{side}_gripper"] = (-1.8030294104, 0.32)
    return result


def export_arm(side: str, source: Path, output: Path) -> None:
    tree = ET.parse(source)
    source_root = tree.getroot()
    root_link = f"{side}_Base"
    link_names, selected_joints = descendants(source_root, root_link)
    if len(link_names) != 9 or len(selected_joints) != 8:
        raise RuntimeError(
            f"Unexpected {side} subtree: links={len(link_names)}, joints={len(selected_joints)}"
        )

    robot = ET.Element("robot", {"name": f"alohamini2pro_{side}_arm"})
    material = ET.SubElement(robot, "material", {"name": "white"})
    ET.SubElement(material, "color", {"rgba": "0.9 0.9 0.9 1"})

    source_links = {link.get("name"): link for link in source_root.findall("link")}
    for link in source_root.findall("link"):
        if link.get("name") in link_names:
            robot.append(copy.deepcopy(link))

    limits = calibrated_limits(side)
    for joint in selected_joints:
        exported = copy.deepcopy(joint)
        if exported.get("name") in limits:
            lower, upper = limits[exported.get("name")]
            limit = exported.find("limit")
            limit.set("lower", f"{lower:.12g}")
            limit.set("upper", f"{upper:.12g}")
        robot.append(exported)

    missing = sorted(link_names - set(source_links))
    if missing:
        raise RuntimeError(f"Source URDF is missing links: {missing}")

    ET.indent(robot, space="  ")
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(robot).write(output, encoding="utf-8", xml_declaration=True)

    # Parse the result again and assert it is one connected tree.
    check_root = ET.parse(output).getroot()
    child_links = {joint.find("child").get("link") for joint in check_root.findall("joint")}
    roots = {link.get("name") for link in check_root.findall("link")} - child_links
    if roots != {root_link}:
        raise RuntimeError(f"Exported URDF roots are {sorted(roots)}, expected [{root_link}]")
    print(
        f"Exported {side} arm: {output}\n"
        f"  root={root_link}, links={len(link_names)}, joints={len(selected_joints)}"
    )


def main() -> None:
    args = parse_args()
    output = args.output or (
        ASSET_DIR / "urdf" / f"alohamini2pro_{args.side}_arm.urdf"
    )
    export_arm(args.side, args.source.resolve(), output.resolve())


if __name__ == "__main__":
    main()
