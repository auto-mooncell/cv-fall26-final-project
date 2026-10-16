#!/usr/bin/env python3
"""Build one compact VOID deletion input with an oracle simulator mask."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/gate0_void/input/P05"
SOURCE = ROOT / "data/benchmarks/PCVE-RigidBench/ball_block/ball_block_baseline/video.mp4"
FFMPEG = os.environ.get(
    "FFMPEG",
    "/path/to/causal-video-serial-depth-review/experiments/av_rl_coupling_20261005/bin/ffmpeg",
)


def run(*args: str) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    # 85 frames at the native source cadence; VOID's loader performs its own
    # temporal padding. The block bbox is measured from the first PCVE frame,
    # then conservatively dilated in the 672x384 working resolution.
    run("-i", str(SOURCE), "-vf", "scale=672:384", "-frames:v", "85", "-r", "24", str(OUT / "input_video.mp4"))
    run(
        "-f", "lavfi", "-i", "color=c=white:s=672x384:r=24",
        "-vf", "drawbox=x=280:y=155:w=165:h=130:color=black@1.0:t=fill",
        "-frames:v", "85", "-r", "24", str(OUT / "quadmask_0.mp4"),
    )
    (OUT / "prompt.json").write_text(json.dumps({
        "bg": "A basketball rolls across a wooden floor toward a wooden block. Remove the wooden block so the ball continues rolling without collision."
    }, indent=2) + "\n")
    (OUT / "oracle_metadata.json").write_text(json.dumps({
        "case_id": "P05",
        "source": "PCVE-RigidBench/ball_block/ball_block_baseline",
        "method": "VOID + oracle masks",
        "mask_semantics": "black rectangle is the removed wood_block; white is preserved context",
        "working_resolution": [672, 384],
        "oracle_bbox_xywh": [280, 155, 165, 130],
        "frames": 85,
    }, indent=2) + "\n")
    print(json.dumps({"input": str(OUT), "frames": 85, "mask": "oracle", "case": "P05"}))


if __name__ == "__main__":
    main()
