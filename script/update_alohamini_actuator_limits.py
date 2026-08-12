#!/usr/bin/env python3
"""Apply user-supplied rated actuator limits to AlohaMini2Pro URDF files."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/embodiments/alohamini2pro"
URDFS = [
    ASSET / "urdf/alohamini2pro.urdf",
    ASSET / "urdf/alohamini2pro_right_arm.urdf",
]

LIMITS = {
    "vertical_move": {"velocity": 0.05, "effort": 74.2},
    "shoulder_pan": {"velocity": 4.2, "effort": 1.57},
    "shoulder_lift": {"velocity": 2.48, "effort": 2.21},
    "elbow_flex": {"velocity": 2.48, "effort": 2.21},
    "wrist_flex": {"velocity": 4.2, "effort": 1.57},
    "wrist_yaw_joint": {"velocity": 4.2, "effort": 1.57},
    "wrist_roll": {"velocity": 4.2, "effort": 1.57},
    "gripper": {"velocity": 4.2, "effort": 1.57},
}


def target_for_joint(name: str):
    if name == "vertical_move":
        return LIMITS[name]
    for side in ("left_", "right_"):
        if name.startswith(side):
            return LIMITS.get(name.removeprefix(side))
    return None


def update(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    changed = 0
    for joint in root.findall("joint"):
        name = joint.get("name")
        target = target_for_joint(name)
        if target is None:
            continue
        pattern = re.compile(
            rf'(<joint\b[^>]*\bname\s*=\s*"{re.escape(name)}"[^>]*>.*?</joint>)',
            re.DOTALL,
        )
        match = pattern.search(text)
        if match is None:
            raise RuntimeError(f"{path}: joint block not found: {name}")
        block = match.group(1)
        limit_match = re.search(r"<limit\b[^>]*/>", block, re.DOTALL)
        if limit_match is None:
            raise RuntimeError(f"{path}: limit not found: {name}")
        limit = limit_match.group(0)
        for field in ("velocity", "effort"):
            value = f"{target[field]:g}"
            replacement, count = re.subn(
                rf'({field}\s*=\s*")[^"]+(\")',
                rf"\g<1>{value}\2",
                limit,
                count=1,
            )
            if count != 1:
                raise RuntimeError(f"{path}: {field} attribute not found: {name}")
            limit = replacement
        new_block = block[: limit_match.start()] + limit + block[limit_match.end() :]
        text = text[: match.start()] + new_block + text[match.end() :]
        changed += 1
    path.write_text(text, encoding="utf-8")
    print(f"[WRITE] {path}: updated {changed} joints")


def validate(path: Path) -> None:
    root = ET.parse(path).getroot()
    checked = 0
    for joint in root.findall("joint"):
        target = target_for_joint(joint.get("name"))
        if target is None:
            continue
        limit = joint.find("limit")
        for field in ("velocity", "effort"):
            actual = float(limit.get(field))
            if abs(actual - target[field]) > 1e-12:
                raise RuntimeError(
                    f"{path}: {joint.get('name')}.{field}={actual}, expected={target[field]}"
                )
        checked += 1
    print(f"[OK] {path}: validated {checked} joints")


def main() -> None:
    for path in URDFS:
        update(path)
        validate(path)


if __name__ == "__main__":
    main()
