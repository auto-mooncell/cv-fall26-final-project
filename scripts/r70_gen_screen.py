"""Round 70: physics-only screen of the pre-declared ball_block ADD candidates (PyBullet, the authors' simulator; no
render, no method output). For every candidate: does the ball touch the added block, how far does the ball's path move
against the no-block run, and is the block's start inside the frame (pinhole with the renderer's fixed camera).
Writes runs/r70/gen_screen.json. Usage: r70_gen_screen.py (venv r70_bullet)."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
SIM = R / "runs/r70/gen/scripts/ball_block/simulate_ball_block_impact.py"
BALL_R = 0.34
BLOCK = (0.23, -0.02, 0.35)
DIMS = (0.92, 0.58, 0.70)
CAM = {"side_impact": ((3.9, -5.7, 2.35), (0.05, -0.05, 0.45), 46.0),
       "drop_onto_block": ((3.9, -5.92, 2.77), (0.18, -0.02, 0.88), 41.0)}

# Pre-declared candidates (written before any screen output): (motion, x, y, yaw_deg)
CANDS = [("side_impact", x, y, yaw) for (x, y, yaw) in [
    (-1.6, -0.02, 0), (-0.7, -0.02, 0), (1.1, -0.02, 0), (0.23, 0.40, 0), (0.23, -0.55, 0),
    (0.23, -0.02, 35), (-0.7, 0.35, -30), (1.1, -0.45, 20), (-1.6, 0.45, 45), (0.23, -0.02, 90)]] + \
    [("drop_onto_block", x, y, yaw) for (x, y, yaw) in [
        (0.23, -0.02, 0), (0.53, -0.02, 0), (-0.15, -0.02, 0), (0.23, 0.30, 0), (0.23, -0.34, 0), (0.23, -0.02, 45)]]


def ball_start(motion):
    if motion == "side_impact":
        return (-3.15, -0.12, BALL_R + 0.001), (6.0, 0.0, 0.0)
    top = BLOCK[2] + DIMS[2] * 0.5          # aimed at the NOMINAL block (the build computes it before overrides)
    return (BLOCK[0] - 0.16, BLOCK[1], top + BALL_R + 1.32), (0.18, 0.0, -0.18)


def sim(motion, loc, yaw, active):
    b, v = ball_start(motion)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "p.json"
        subprocess.run([sys.executable, str(SIM), "--out", str(out), "--fps", "24", "--duration-sec", "4.0",
                        "--ball-radius", str(BALL_R), "--ball-initial-location", *map(str, b),
                        "--block-location", *map(str, loc), "--block-yaw-deg", str(yaw),
                        "--ball-initial-velocity", *map(str, v), "--block-active", str(int(active))],
                       check=True, capture_output=True)
        return json.loads(out.read_text())


def project(p, motion):
    loc, tgt, lens = CAM[motion]
    loc, tgt, p = map(np.asarray, (loc, tgt, p))
    f = tgt - loc
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = p - loc
    z = d @ f
    fx = lens / 32.0 * 1280
    return 640 + fx * (d @ r) / z, 360 - fx * (d @ u) / z


def main():
    out = {}
    base = {m: sim(m, BLOCK, 0, False) for m in ("side_impact", "drop_onto_block")}
    for motion, x, y, yaw in CANDS:
        k = f"{motion}_{x}_{y}_{yaw}"
        rec = sim(motion, (x, y, 0.35), yaw, True)
        q = rec["quality"]
        bp = np.array([f["ball_location"] for f in rec["frames"]])
        b0 = np.array([f["ball_location"] for f in base[motion]["frames"]])
        dev = float(np.linalg.norm(bp - b0, axis=1).max())
        u, v = project((x, y, 0.35), motion)
        inside = bool(80 < u < 1200 and 60 < v < 660)
        out[k] = {"motion": motion, "block_location": [x, y, 0.35], "block_yaw_deg": yaw,
                  "min_gap": q["min_ball_block_gap"], "contact_frame": q["contact_frame"],
                  "ball_dev_m": round(dev, 3), "block_disp_m": q["block_displacement"], "block_tip_deg": q["block_tip_deg"],
                  "block_uv": [round(u), round(v)], "inside": inside,
                  "keep": bool(q["contact_frame"] is not None and dev > 0.1 and inside)}
        print(k, out[k], flush=True)
    json.dump(out, open(R / "runs/r70/gen_screen.json", "w"), indent=1)
    print("keep", sum(v["keep"] for v in out.values()), "of", len(out))


if __name__ == "__main__":
    main()
