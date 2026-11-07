"""Round 37b: oracle-outcome arm O. Same inputs as S/SP; prompt = the edited state line + my pre-registered expected
outcome written in the predictor's style (instead of the predictor's text). Separates predictor errors from H3 limits.
-> runs/r37/inputs_O/<E>"""
import json
import os
import sys
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r37"
sys.path.insert(0, str(R / "scripts"))
import r37_run as RR

OUT = {
 "E1": "The stick hits the rightmost domino and the whole row of eight dominoes falls over one after another from right to left, including the four on the left, until all lie flat on the table.",
 "E2": "The mug falls onto the thick pillow, sinks slightly into it and comes to rest on the pillow without breaking.",
 "E3": "The ball rolls into the cardboard box, which stays standing in place, and the ball stops at the box or bounces back a little to the left; it does not roll off the table.",
 "E4": "The ball hits the bare wooden table and bounces up several times, each bounce lower, then rolls a little on the table.",
 "E5": "The ball keeps rolling to the right across the empty table and leaves the frame on the right; it does not come back.",
 "E6": "When the gripper releases the pink block, the blue block's unsupported left end tips down to the left and the blue block falls off the yellow block, and the pink block falls to the table with it.",
 "E7": "The ball keeps rolling to the right across the empty table and leaves the frame on the right; it does not come back.",
 "E8": "The grey ball hits the wooden block, which stays in place, and the grey ball stops or bounces back to the left; the brown ball keeps rolling to the left along the back of the table, unaffected.",
}

for e, (s, _, _, state) in RR.E.items():
    d = O / "inputs_O" / e
    d.mkdir(parents=True, exist_ok=True)
    for f in ("none.mp4", "src.mp4"):
        if not (d / f).exists():
            os.symlink((O / "inputs_S" / e / f).resolve(), d / f)
    (d / "prompt.txt").write_text(state + " " + OUT[e])
    json.dump({"pair": e, "t_e": 8, "frames": 96, "arm": "r37 O", "src_item": s}, open(d / "meta.json", "w"))
print("inputs_O done")
