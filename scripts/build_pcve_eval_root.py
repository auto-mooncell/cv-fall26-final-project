"""Build a minimal PCVE-RigidBench root for the Gate 0 cases we actually ran.

The official harness reads {root}/benchmark_manifest.json and resolves every path relative to the root;
predictions live at {root}/predictions/{baseline}/videos/{scene}/{case_id}.mp4. Our local copy of the
benchmark uses data/benchmarks/PCVE-RigidBench/{scene}/{case}/..., so this script writes a filtered
manifest (only our cases) and symlinks the GT media into the layout the manifest expects. It also links
predictions for each requested baseline plus a `no_edit` control (the source clip), whose PES must be 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("/path/to/project")
LOCAL = ROOT / "data/benchmarks/PCVE-RigidBench"


def link(dst: Path, src: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def fetch_from_hub(rel: str, dst: Path) -> None:
    """Download one benchmark file from the official HF dataset into the local copy."""
    import urllib.request
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/ccmoony/PCVE-RigidBench/resolve/main/{rel}"
    urllib.request.urlretrieve(url, dst)


def local_path(manifest_rel: str) -> Path:
    # manifest: scenes/<scene>/cases/<case>/<file>  ->  local: <scene>/<case>/<file>
    parts = Path(manifest_rel).parts
    assert parts[0] == "scenes" and parts[2] == "cases", manifest_rel
    return LOCAL.joinpath(parts[1], *parts[3:])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs/pcve_eval_root")
    p.add_argument("--baseline", action="append", default=[],
                   help="name=dir holding simulator.<Pxx>.mp4 predictions (repeatable)")
    p.add_argument("--all-add", action="store_true", help="include every ADD task of the benchmark")
    p.add_argument("--include", type=Path, default=None,
                   help="JSON list of [scene, case_id, ...]: build a root with exactly these cases (ids R01..)")
    a = p.parse_args()

    full = json.loads((LOCAL / "benchmark_manifest.json").read_text())
    gate0 = json.loads((ROOT / "runs/gate0_manifest.json").read_text())
    ours = {c["case_id"]: c for c in gate0["cases"] if c["source"] == "PCVE-RigidBench"}
    by_key = {(e["scene"], e["case_id"]): e for e in full["edits"]}

    edits, mapping = [], {}
    selected = []
    if a.include is not None:  # round 3: explicit case list instead of the Gate 0 cases
        ours = {}
        selected = [(f"R{i + 1:02d}", c[0], c[1]) for i, c in enumerate(json.loads(a.include.read_text()))]
    for pid, case in sorted(ours.items()):
        _, scene, _, case_id = Path(case["asset_id"]).parts  # scenes/<scene>/cases/<case_id>
        selected.append((pid, scene, case_id))
    if a.all_add:  # the paper's full Add subset (7 tasks); extra ones get ids X01.. and no Gate 0 baseline videos
        have = {(s, c) for _, s, c in selected}
        extra = sorted((e["scene"], e["case_id"]) for e in full["edits"] if e["edit_kind"] == "ADD" and (e["scene"], e["case_id"]) not in have)
        selected += [(f"X{i + 1:02d}", s, c) for i, (s, c) in enumerate(extra)]
    for pid, scene, case_id in selected:
        edit = by_key[(scene, case_id)]
        for key in ("source_video", "edited_video", "ground_truth"):
            if not local_path(edit[key]).exists():
                fetch_from_hub(edit[key], local_path(edit[key]))
            link(a.out / edit[key], local_path(edit[key]))
        # The physics scorer also reads the *source* case's ground truth (PhysicsScorer._plan).
        base_rel = f"scenes/{scene}/cases/{edit['source_case_id']}/ground_truth_transforms.json"
        base_local = local_path(base_rel)
        if not base_local.exists():
            fetch_from_hub(base_rel, base_local)
        link(a.out / base_rel, base_local)
        edits.append(edit)
        mapping[pid] = (scene, case_id)
    manifest = dict(full, edits=edits)
    (a.out / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=1))

    for spec in a.baseline + ["no_edit=SOURCE"]:
        name, pred_dir = spec.split("=", 1)
        for pid, (scene, case_id) in mapping.items():
            edit = by_key[(scene, case_id)]
            src = local_path(edit["source_video"]) if pred_dir == "SOURCE" else Path(pred_dir) / f"simulator.{pid}.mp4"
            if src.exists():
                link(a.out / "predictions" / name / "videos" / scene / f"{case_id}.mp4", src)
    (a.out / "gate0_case_map.json").write_text(json.dumps(mapping, indent=1))
    kinds = {}
    for e in edits:
        kinds[e["edit_kind"]] = kinds.get(e["edit_kind"], 0) + 1
    print(f"eval root {a.out}: {len(edits)} cases {kinds}")


if __name__ == "__main__":
    main()
