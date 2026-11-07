"""Round 35 B: V-JEPA 2 best-of-N selection on the round-29 clip pools (labels from the round-29 table in RESEARCH.md).
Selector = lowest mean surprise (scripts/r34_vjepa.py); control = lowest motion energy (scripts/r34_vjepa_ctrl.py).
Out runs/r35/select.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r34_vjepa as V  # noqa: E402
from r34_vjepa_ctrl import energy  # noqa: E402

ITEMS = ["A_ball_train", "A_ball_block_fall", "A_duck_box_fall", "A_stack_release", "B_cup_duck", "B_cup_train"]


def pool(n):
    out = []
    for s in (42, 2):
        out.append((f"r28_neutral_s{s}", R / "runs/r28/h3" / f"{n}__f3_s{s}.npz", False))
    for s in (3, 4, 5, 6):
        out.append((f"S_s{s}", R / "runs/r29/h3_seed" / f"{n}__f3_s{s}.npz", False))
    for s in (42, 2):
        out.append((f"K_s{s}", R / "runs/r29/h3_kf" / f"{n}__kf_s{s}.npz", n == "A_ball_train" and s == 42))
    for s in (42, 2):
        out.append((f"O_s{s}", R / "runs/r29/h3_out" / f"{n}__f3_s{s}.npz", True))
    return [x for x in out if x[1].exists()]


def main():
    from transformers import VJEPA2Model
    model = VJEPA2Model.from_pretrained(V.MP, dtype=torch.bfloat16).cuda().eval()
    prev = json.load(open(R / "runs/r34/vjepa.json"))["clips"]
    res = {}
    for n in ITEMS:
        rows = []
        for tag, f, ok in pool(n):
            v = np.load(f)["gen"]
            key = {"r28_neutral_s42": f"r28/{n}_s42", "r28_neutral_s2": f"r28/{n}_s2", "O_s42": f"r29O/{n}_s42",
                   "O_s2": f"r29O/{n}_s2"}.get(tag)
            s = prev[key]["mean"] if key in prev else float(np.mean(V.surprise(model, V.prep(v))))
            rows.append({"clip": tag, "ok": ok, "surprise": s, "energy": energy(v)})
            print(n, tag, ok, round(s, 4), round(rows[-1]["energy"], 4), flush=True)
        bv = min(rows, key=lambda r: r["surprise"])
        be = min(rows, key=lambda r: r["energy"])
        rk = sorted(rows, key=lambda r: r["surprise"])
        res[n] = {"rows": rows, "vjepa_top1": bv["clip"], "vjepa_ok": bv["ok"], "energy_top1": be["clip"],
                  "energy_ok": be["ok"], "best_ok_rank": 1 + min(i for i, r in enumerate(rk) if r["ok"]), "n": len(rows),
                  "n_ok": sum(r["ok"] for r in rows)}
    print("V-JEPA top-1 ok:", sum(r["vjepa_ok"] for r in res.values()), "/", len(res),
          "| energy top-1 ok:", sum(r["energy_ok"] for r in res.values()), "/", len(res),
          "| chance:", round(sum(r["n_ok"] / r["n"] for r in res.values()), 2))
    (R / "runs/r35").mkdir(exist_ok=True)
    json.dump(res, open(R / "runs/r35/select.json", "w"), indent=1)
    print("select done")


if __name__ == "__main__":
    main()
