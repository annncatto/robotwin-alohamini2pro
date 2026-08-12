#!/usr/bin/env python3
"""Generate deterministic VHACD collision pieces for AlohaMini2Pro jaws."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = REPO_ROOT / "assets/embodiments/alohamini2pro"
SOURCE = ASSET_DIR / "alohamini2pro_meshes/left_Moving_Jaw.STL"
OUTPUT_DIR = ASSET_DIR / "collision_meshes"

VHACD_OPTIONS = {
    "maxConvexHulls": 6,
    "resolution": 100000,
    "minimumVolumePercentErrorAllowed": 2.0,
    "maxNumVerticesPerCH": 32,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-json", type=Path, default=Path("/tmp/alohamini_moving_jaw_vhacd.json"))
    args = parser.parse_args()

    mesh = trimesh.load_mesh(SOURCE, process=True)
    pieces = [
        trimesh.Trimesh(**item, process=True)
        for item in trimesh.decomposition.convex_decomposition(mesh, **VHACD_OPTIONS)
    ]
    # Stable names independent of the decomposition library's return order.
    pieces.sort(key=lambda part: tuple(np.round(part.centroid[[1, 2, 0]], 9)))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    expected = set()
    records = []
    for index, piece in enumerate(pieces):
        destination = OUTPUT_DIR / f"moving_jaw_vhacd_{index:02d}.stl"
        piece.export(destination, file_type="stl")
        expected.add(destination.name)
        records.append({
            "file": destination.name,
            "sha256": sha256(destination),
            "faces": int(len(piece.faces)),
            "volume_cm3": float(abs(piece.volume) * 1e6),
            "bounds_mm": np.asarray(piece.bounds * 1000.0).tolist(),
        })

    stale = [path for path in OUTPUT_DIR.glob("moving_jaw_vhacd_*.stl") if path.name not in expected]
    if stale:
        raise RuntimeError(f"Refusing to leave stale generated pieces: {stale}")

    report = {
        "schema_version": 1,
        "source": str(SOURCE.relative_to(REPO_ROOT)),
        "source_sha256": sha256(SOURCE),
        "source_volume_cm3": float(abs(mesh.volume) * 1e6),
        "single_convex_hull_volume_cm3": float(abs(mesh.convex_hull.volume) * 1e6),
        "vhacd_options": VHACD_OPTIONS,
        "piece_count": len(records),
        "piece_volume_total_cm3": float(sum(item["volume_cm3"] for item in records)),
        "pieces": records,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
