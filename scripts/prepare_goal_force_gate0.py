#!/usr/bin/env python3
"""Prepare a small, explicit Goal Force Gate-0 probe set.

Goal Force accepts a still image plus a point/force control.  The PCVE and
CausalCascade clips are therefore represented by their first frame.  Force
cases are evaluated as native Goal Force inputs; insertion cases are included
only as labelled interface probes because the model has no object-insertion
condition.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "third_party/Goal-Force/datasets/gate0_intervention"
SRC = ROOT / "data/gate0_wan_inputs/simulator"

# case, category, target x/y in the 832x480 image, angle, force, target mass,
# and a concise prompt.  Coordinates are explicit probe annotations, not GT
# object tracks; the corresponding simulator target remains in the manifest.
CASES = [
    ("P06", "force", 416, 240, 0.0, 350.0, 2.0, "A ball receives a strong push and travels forward across the scene."),
    ("P07", "force", 450, 255, 0.0, 350.0, 3.5, "A bowling ball hits the pins and the pins fall with physically plausible motion."),
    ("P08", "force", 445, 245, 180.0, 300.0, 2.0, "A stone is pushed across the surface and collides with another stone."),
    ("P10", "force", 415, 240, 90.0, 350.0, 2.0, "A ball is moved by a force and the platform responds in a physically plausible way."),
    ("P12", "force", 440, 250, 0.0, 350.0, 3.5, "A ball pushes a domino line, causing a physically plausible chain reaction."),
    ("P01", "insertion_proxy", 430, 240, 0.0, 350.0, 2.0, "A mallet appears in the gap and changes the air hockey collision."),
    ("P02", "insertion_proxy", 430, 245, 180.0, 350.0, 2.0, "A stone is inserted before the red stone and changes the collision."),
    ("P04", "insertion_proxy", 445, 245, 0.0, 350.0, 2.0, "A ball is inserted midway and changes the pool collision."),
]

FIELDS = [
    "image", "projectile_force_angle", "projectile_force_magnitude",
    "projectile_coordx", "projectile_coordy", "projectile_mass",
    "target_indirect_force_angle", "target_indirect_force_magnitude",
    "target_coordx", "target_coordy", "target_mass", "width", "height",
    "caption",
]


def main() -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    records = []
    for case, category, x, y, angle, force, mass, caption in CASES:
        source = SRC / case / "first_frame.png"
        if not source.exists():
            raise FileNotFoundError(source)
        image_name = f"{case}.png"
        Image.open(source).convert("RGB").resize((832, 480), Image.Resampling.LANCZOS).save(OUT / "images" / image_name)
        csv_path = OUT / f"{case}.csv"
        row = {
            "image": image_name,
            "projectile_force_angle": -1.0,
            "projectile_force_magnitude": -1.0,
            "projectile_coordx": x,
            "projectile_coordy": y,
            "projectile_mass": -1,
            "target_indirect_force_angle": angle,
            "target_indirect_force_magnitude": force,
            "target_coordx": x,
            "target_coordy": y,
            "target_mass": mass,
            "width": 832,
            "height": 480,
            "caption": caption,
        }
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerow(row)
        records.append({
            "case_id": case,
            "category": category,
            "csv": str(csv_path),
            "image": str(OUT / "images" / image_name),
            "interface_note": "Goal Force native" if category == "force" else "insertion not expressible; indirect-force proxy only",
        })
    (OUT / "manifest.json").write_text(json.dumps({"version": 1, "cases": records}, indent=2) + "\n")
    print(json.dumps({"count": len(records), "native_force": 5, "insertion_probes": 3}, indent=2))


if __name__ == "__main__":
    main()
