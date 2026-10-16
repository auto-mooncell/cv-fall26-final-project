"""Fetch only the Gate 0 benchmark slice and write a checksummed manifest."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
PCVE_BASE = "https://huggingface.co/datasets/ccmoony/PCVE-RigidBench/resolve/main/"
CC_BASE = "https://huggingface.co/datasets/deepdeltalab/CausalCascade/resolve/main/"


def fetch(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size:
        return
    urllib.request.urlretrieve(url, out)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pcve_case(case_id: str, scene: str, case: str, category: str) -> dict:
    rel = f"scenes/{scene}/cases/{case}"
    base_rel = f"scenes/{scene}/cases/{scene}_baseline"
    out = ROOT / "data" / "benchmarks" / "PCVE-RigidBench" / scene / case
    for name in ("video.mp4", "ground_truth_transforms.json", "prompts.json"):
        fetch(PCVE_BASE + rel + "/" + name, out / name)
    baseline = ROOT / "data" / "benchmarks" / "PCVE-RigidBench" / scene / f"{scene}_baseline"
    fetch(PCVE_BASE + base_rel + "/video.mp4", baseline / "video.mp4")
    files = [out / n for n in ("video.mp4", "ground_truth_transforms.json", "prompts.json")]
    files.append(baseline / "video.mp4")
    return {
        "case_id": case_id,
        "source": "PCVE-RigidBench",
        "category": category,
        "asset_id": rel,
        "license": "benchmark data: repository README; source assets retain Sketchfab CC licenses and Poly Haven/ambientCG CC0",
        "source_video": str((baseline / "video.mp4").relative_to(ROOT)),
        "target_video": str((out / "video.mp4").relative_to(ROOT)),
        "intervention_json": str((out / "prompts.json").relative_to(ROOT)),
        "checksum": {str(p.relative_to(ROOT)): digest(p) for p in files},
    }


def causal_case(case_id: str, row: dict) -> dict:
    root = ROOT / "data" / "benchmarks" / "CausalCascade" / case_id.replace("/", "__")
    assets = {
        "factual_initial_frame": row["factual_initial_frame"]["bytes"],
        "counterfactual_initial_frame": row["counterfactual_initial_frame"]["bytes"],
    }
    files: list[Path] = []
    for name, blob in assets.items():
        p = root / f"{name}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
        files.append(p)
    for key in ("factual_reference_video_path", "counterfactual_reference_video_path", "counterfactual_prompt_path", "delta_json_path"):
        rel = row[key]
        p = root / Path(rel).name
        fetch(CC_BASE + rel, p)
        files.append(p)
    return {
        "case_id": case_id,
        "source": "CausalCascade",
        "category": row["edit_type"],
        "asset_id": row["pair_id"],
        "license": "dataset CC BY 4.0 (CausalCascade README); code MIT",
        "source_video": str((root / Path(row["factual_reference_video_path"]).name).relative_to(ROOT)),
        "target_video": str((root / Path(row["counterfactual_reference_video_path"]).name).relative_to(ROOT)),
        "intervention_json": str((root / Path(row["delta_json_path"]).name).relative_to(ROOT)),
        "checksum": {str(p.relative_to(ROOT)): digest(p) for p in files},
    }


def main() -> int:
    pcve_specs = [
        ("P01", "air_hockey_chain", "edit_add_mallet_last_gap", "insertion_geometry"),
        ("P02", "curling_collision", "edit_add_stone_before_red", "insertion_geometry"),
        ("P03", "curling_collision", "edit_add_stone_before_yellow", "insertion_geometry"),
        ("P04", "pool_collision", "edit_add_ball_midway", "insertion_geometry"),
        ("P05", "ball_block", "edit_remove_block", "removal"),
        ("P06", "bouncing_ball", "edit_strong_push", "initial_velocity"),
        ("P07", "bowling", "edit_heavy_pins", "mass"),
        ("P08", "curling_collision", "edit_bouncy_stones", "friction_restitution"),
        ("P13", "ball_block", "edit_remove_block_after_impact", "timing_control"),
        ("P14", "pool_collision", "edit_add_ball_near_target", "no_contact_control"),
        ("P15", "curling_collision", "edit_yellow_at_rest", "state_control"),
        ("P16", "bouncing_ball", "edit_dead_ball_after_first_bounce", "timing_control"),
    ]
    cases = [pcve_case(*spec) for spec in pcve_specs]
    parquet = ROOT / "cache" / "cc_rq2_pairs.parquet"
    if not parquet.exists():
        fetch(CC_BASE + "tables/rq2_pairs.parquet", parquet)
    table = pq.read_table(parquet, columns=[
        "pair_id", "edit_type", "factual_initial_frame", "counterfactual_initial_frame",
        "factual_reference_video_path", "counterfactual_reference_video_path",
        "counterfactual_prompt_path", "delta_json_path",
    ])
    rows = {r["edit_type"]: r for r in table.to_pylist()}
    for case_id, edit_type in (("P09", "delete"), ("P10", "move"), ("P11", "scale"), ("P12", "mass")):
        cases.append(causal_case(case_id, rows[edit_type]))
    cases.sort(key=lambda item: item["case_id"])
    real = [{
        "case_id": f"R{i:02d}", "status": "planned_self_capture", "source": "project-owned capture",
        "license": "project-owned; release only after capture consent and metadata record",
        "asset_id": f"self_capture_{i:02d}", "intervention_json": None,
    } for i in range(1, 21)]
    manifest = {
        "version": 1,
        "notes": "P01-P16 are downloaded simulator-grounded cases. R01-R20 are reserved for licensed project-owned captures; no unlicensed stock media is included.",
        "cases": cases,
        "real_cases": real,
    }
    out = ROOT / "runs" / "gate0_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(cases)} grounded and {len(real)} real-case entries to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
