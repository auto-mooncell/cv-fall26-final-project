"""Build the small first-frame/prompt layout expected by the Wan2.2 runner.

The source benchmark media stay in their original locations.  This script
creates at most one decoded PNG and one prompt file per P01--P16 case under
the ignored ``data/gate0_wan_inputs`` directory; it never exports video
frames.  Existing files are replaced only when ``--overwrite`` is supplied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runs" / "gate0_manifest.json"
OUT = ROOT / "data" / "gate0_wan_inputs"


def first_frame(video: Path, output: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"could not decode first frame: {video}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f"could not write {output}")


def pcve_prompt(path: Path) -> str:
    spec = json.loads(path.read_text(encoding="utf-8"))
    prompts = spec.get("prompts", {})
    for bucket in ("quantitative", "vague"):
        value = prompts.get(bucket, {}).get("en")
        if value:
            return value
    return spec.get("edit_summary") or spec.get("edit_dsl") or "Generate the physically correct edited continuation."


def build_case(case: dict, out: Path, overwrite: bool) -> None:
    case_id = case["case_id"]
    case_dir = out / "simulator" / case_id
    image = case_dir / "first_frame.png"
    prompt = case_dir / "prompt.txt"
    if not overwrite and image.exists() and prompt.exists():
        return

    source = ROOT / case["source_video"]
    intervention = ROOT / case["intervention_json"] if case.get("intervention_json") else None
    if case["source"] == "PCVE-RigidBench":
        if not source.exists() or intervention is None or not intervention.exists():
            raise FileNotFoundError(f"missing PCVE source for {case_id}")
        first_frame(source, image)
        text = pcve_prompt(intervention)
    elif case["source"] == "CausalCascade":
        # CausalCascade exposes a counterfactual initial frame alongside a
        # state-only prompt; use that frame so the generated rollout starts
        # from the intervention world represented by the paired target.
        cf = source.parent / "counterfactual_initial_frame.png"
        if not cf.exists():
            raise FileNotFoundError(f"missing CausalCascade counterfactual frame for {case_id}")
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(cf.read_bytes())
        text = (source.parent / "prompt.txt").read_text(encoding="utf-8").strip()
    else:
        raise ValueError(f"unsupported source for {case_id}: {case['source']}")
    prompt.parent.mkdir(parents=True, exist_ok=True)
    prompt.write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if c["case_id"].startswith("P")]
    for case in cases:
        build_case(case, args.output, args.overwrite)
    print(f"prepared {len(cases)} cases under {args.output}")


if __name__ == "__main__":
    main()
