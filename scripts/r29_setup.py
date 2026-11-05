"""Round 29 input sets (no GPU). Items = the 7 round-28 failures. Every set links the round-28 inputs (src.mp4, none.mp4,
meta.json) and writes its own prompt.txt:
  runs/r29/inputs_seed/<pair>  : round-28 prompt (arm S, seeds 3-6)
  runs/r29/inputs_out/<pair>   : outcome prompt (arm O)
  runs/r29/inputs_kf/<pair>    : round-28 prompt + first.png (frame 0 of none.mp4) for the I2VA keyframe arm K"""
import json
import os
from pathlib import Path

import av
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r29"
ITEMS = {
    "A_ball_train": "The grey ball rolls into the dark ball and stops; the push passes through the dark ball and the orange ball shoots away to the right and rolls off.",
    "A_ball_block_fall": "The brown ball and the red block drop from the grippers and fall straight down onto the cushion, where they land and stay.",
    "A_duck_box_fall": "The yellow rubber duck drops from the gripper and falls straight down into the dark green box, disappearing inside it.",
    "A_stack_release": "The gripper lets go and the stack topples: the blue block and the yellow block fall off the red block and land on the table.",
    "A_duck_hit": "The dark ball rolls into the rubber duck, pushes the duck a little to the side and bounces back off it.",
    "B_cup_duck": "The dark ball rolls into the empty paper cup and knocks it over; the light cup tumbles away across the table.",
    "B_cup_train": "The grey ball rolls into the empty paper cup and knocks it over; the light cup tumbles away across the table.",
}


def main():
    for sub in ("inputs_seed", "inputs_out", "inputs_kf"):
        for pair, outcome in ITEMS.items():
            src = R / "runs/r28/inputs" / pair
            d = O / sub / pair
            d.mkdir(parents=True, exist_ok=True)
            for f in ("src.mp4", "none.mp4", "meta.json"):
                if not (d / f).exists():
                    os.symlink(src / f, d / f)
            base = (src / "prompt.txt").read_text().strip()
            (d / "prompt.txt").write_text(base + " " + outcome if sub == "inputs_out" else base)
            if sub == "inputs_kf":
                with av.open(str(src / "none.mp4")) as c:
                    f0 = next(c.decode(video=0)).to_ndarray(format="rgb24")
                Image.fromarray(f0).save(d / "first.png")
    print("ok", len(ITEMS))


if __name__ == "__main__":
    main()
