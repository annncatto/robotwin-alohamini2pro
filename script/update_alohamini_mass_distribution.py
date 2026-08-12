#!/usr/bin/env python3
"""Apply the measured AlohaMini2Pro assembly-mass constraints to its URDFs.

The assembly totals are measured. Per-link values are an engineering estimate:
fixed chassis links use a documented lumped split, the lifted carriage uses a
documented split, and each arm keeps the original CAD relative mass ratios after
assigning 0.2 kg to its wrist camera. Existing inertia tensors are scaled by the
same ratio as mass while their CAD centers of mass are retained.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets" / "embodiments" / "alohamini2pro"
FULL_URDF = ASSET / "urdf" / "alohamini2pro.urdf"
RIGHT_ARM_URDF = ASSET / "urdf" / "alohamini2pro_right_arm.urdf"

ORIGINAL_MASSES = {
    "base_link": 8.86139507603108,
    "vertical_link": 1.2335419276614,
    "chest_camera": 10.0950259540064,
    "Link2_dp": 10.0950259540064,
    "Link3_dp": 10.0950259540064,
    "Link4_dp": 10.0950259540064,
    "back_camera": 10.0950259540064,
    "front_camera": 10.0950259540064,
}

ARM_ORIGINAL = {
    "Base": 0.193184127927598,
    "Rotation_Pitch": 0.0317343546239167,
    "Upper_Arm": 0.26488994104406,
    "Lower_Arm": 0.270278659255739,
    "Wrist_Pitch_Roll": 0.0304496388844339,
    "wrist_yaw": 0.105279930567343,
    "Fixed_Jaw": 0.0820209259289823,
    "Moving_Jaw": 0.0288040630212379,
    "camera": 1.15055846064821,
}

TARGET_MASSES = {
    # Fixed/non-lifted subtree: 10.9 kg in total.
    "base_link": 9.6,
    "Link2_dp": 0.3,
    "Link3_dp": 0.3,
    "Link4_dp": 0.3,
    "back_camera": 0.2,
    "front_camera": 0.2,
    # Lift carriage without arms: 1.1 kg in total.
    "vertical_link": 0.9,
    "chest_camera": 0.2,
}

# Each complete arm including wrist camera is 2.0 kg. Reserve 0.2 kg for the
# camera/mount and distribute the remaining 1.8 kg using the CAD relative ratios.
_ARM_NON_CAMERA_TOTAL = sum(value for key, value in ARM_ORIGINAL.items() if key != "camera")
for side in ("left", "right"):
    for suffix, original_mass in ARM_ORIGINAL.items():
        TARGET_MASSES[f"{side}_{suffix}"] = (
            0.2 if suffix == "camera" else 1.8 * original_mass / _ARM_NON_CAMERA_TOTAL
        )
        ORIGINAL_MASSES[f"{side}_{suffix}"] = original_mass

INERTIA_FIELDS = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def _format(value: float) -> str:
    return f"{value:.15g}"


def update_urdf(path: Path, allowed_links: set[str]) -> None:
    text = path.read_text(encoding="utf-8")
    changed = []

    for name in sorted(allowed_links):
        target = TARGET_MASSES[name]
        original = ORIGINAL_MASSES[name]
        pattern = re.compile(
            rf'(<link\b[^>]*\bname\s*=\s*"{re.escape(name)}"[^>]*>.*?</link>)',
            re.DOTALL,
        )
        match = pattern.search(text)
        if match is None:
            raise RuntimeError(f"{path}: link {name!r} not found")
        block = match.group(1)
        mass_match = re.search(r'<mass\b[^>]*\bvalue\s*=\s*"([^"]+)"', block)
        if mass_match is None:
            raise RuntimeError(f"{path}: link {name!r} has no inertial mass")
        current = float(mass_match.group(1))
        if abs(current - target) < 1e-12:
            continue
        if abs(current - original) > 1e-9:
            raise RuntimeError(
                f"{path}: refusing to rescale {name}: current={current}, "
                f"expected original={original} or target={target}"
            )

        ratio = target / current
        new_block, count = re.subn(
            r'(<mass\b[^>]*\bvalue\s*=\s*")[^"]+("[^>]*>)',
            rf'\g<1>{_format(target)}\2',
            block,
            count=1,
        )
        if count != 1:
            raise RuntimeError(f"{path}: could not replace mass for {name}")
        for field in INERTIA_FIELDS:
            attr = re.compile(rf'({field}\s*=\s*")([^"]+)(")')
            value_match = attr.search(new_block)
            if value_match is None:
                raise RuntimeError(f"{path}: missing inertia {field} for {name}")
            scaled = float(value_match.group(2)) * ratio
            new_block = attr.sub(rf'\g<1>{_format(scaled)}\3', new_block, count=1)

        text = text[: match.start()] + new_block + text[match.end() :]
        changed.append(name)

    path.write_text(text, encoding="utf-8")
    print(f"[WRITE] {path}: updated {len(changed)} links")


def masses(path: Path) -> dict[str, float]:
    root = ET.parse(path).getroot()
    result = {}
    for link in root.findall("link"):
        mass = link.find("inertial/mass")
        if mass is not None:
            result[link.get("name")] = float(mass.get("value"))
    return result


def validate() -> None:
    full = masses(FULL_URDF)
    left = sum(value for name, value in full.items() if name.startswith("left_"))
    right = sum(value for name, value in full.items() if name.startswith("right_"))
    carriage = full["vertical_link"] + full["chest_camera"]
    fixed = sum(full[name] for name in ("base_link", "Link2_dp", "Link3_dp", "Link4_dp", "back_camera", "front_camera"))
    checks = {
        "whole robot": (sum(full.values()), 16.0),
        "left arm": (left, 2.0),
        "right arm": (right, 2.0),
        "T carriage without arms": (carriage, 1.1),
        "lifted subtree": (carriage + left + right, 5.1),
        "fixed subtree": (fixed, 10.9),
        "standalone right arm": (sum(masses(RIGHT_ARM_URDF).values()), 2.0),
    }
    for label, (actual, expected) in checks.items():
        if abs(actual - expected) > 1e-9:
            raise RuntimeError(f"{label}: expected {expected}, got {actual}")
        print(f"[OK] {label}: {actual:.6f} kg")


def main() -> None:
    update_urdf(FULL_URDF, set(TARGET_MASSES))
    update_urdf(
        RIGHT_ARM_URDF,
        {name for name in TARGET_MASSES if name.startswith("right_")},
    )
    validate()


if __name__ == "__main__":
    main()
