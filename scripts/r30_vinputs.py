"""Round 30 arm V inputs (no GPU): the scene line + the VLM prediction (runs/r30/pred.json) as prompt.txt; video / meta
linked from the round-28 inputs (7 failures -> runs/r30/inputs_v7) or set P (-> runs/r30/inputs_vp)."""
import json
import os
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r30"
FAIL = ["A_ball_train", "A_ball_block_fall", "A_duck_box_fall", "A_stack_release", "A_duck_hit", "B_cup_duck", "B_cup_train"]


def main():
    pred = json.load(open(O / "pred.json"))
    sets = [("inputs_v7", R / "runs/r28/inputs", FAIL), ("inputs_vp", O / "inputs_p", sorted(p.name for p in (O / "inputs_p").iterdir()))]
    for sub, src, pairs in sets:
        for p in pairs:
            if p not in pred:
                print("no prediction", p)
                continue
            d = O / sub / p
            d.mkdir(parents=True, exist_ok=True)
            for f in ("src.mp4", "none.mp4", "meta.json"):
                if not (d / f).exists():
                    os.symlink((src / p / f).resolve(), d / f)
            (d / "prompt.txt").write_text((src / p / "prompt.txt").read_text().strip() + " " + pred[p].strip())
        print(sub, len(list((O / sub).iterdir())))


if __name__ == "__main__":
    main()
