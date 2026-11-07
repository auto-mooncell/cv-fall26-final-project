"""Round 34 V, controls for the V-JEPA 2 result (added after seeing (i) 17/18 and (ii) 11/12, before deciding):
  C-a dumb baseline: motion energy (mean |frame t+1 - frame t| on the 48-frame 12 fps clip at 256 px, frames after the
      12 pinned ones). If lower energy picks the same clips, V-JEPA adds nothing.
  C-b time reversal: V-JEPA surprise of each real clip and each round-29 O clip played backwards (frames 12..95 reversed,
      the pinned prefix kept first). Physically implausible clips must score higher than the forward ones.
Out runs/r34/vjepa_ctrl.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r34_vjepa as V  # noqa: E402


def energy(v):
    x = V.prep(v)[6:]  # after the 12 pinned frames (6 at 12 fps)
    return float((x[1:] - x[:-1]).abs().mean())


def rev(v):
    v = v[:96]
    return np.concatenate([v[:12], v[12:][::-1]], 0)


def main():
    from transformers import VJEPA2Model
    model = VJEPA2Model.from_pretrained(V.MP, dtype=torch.bfloat16).cuda().eval()
    base = json.load(open(R / "runs/r34/vjepa.json"))
    out = {"energy_i": [], "energy_ii": [], "rev": []}
    clips = {}
    for d in sorted((R / "runs/r28/inputs").iterdir()):
        if d.name.startswith("A_"):
            clips[f"real/{d.name}"] = V.load_mp4(d / "src.mp4")
            for s in (42, 2):
                f = R / "runs/r28/h3" / f"{d.name}__f3_s{s}.npz"
                if f.exists():
                    clips[f"r28/{d.name}_s{s}"] = np.load(f)["gen"]
    for n in V.OK6:
        for s in (42, 2):
            for tag, root in (("r29O", "runs/r29/h3_out"), ("r28", "runs/r28/h3")):
                f = R / root / f"{n}__f3_s{s}.npz"
                if f.exists():
                    clips[f"{tag}/{n}_s{s}"] = np.load(f)["gen"]
    E = {k: energy(v) for k, v in clips.items()}
    for n, s, sr, sg, _ in base["pairs_i"]:
        er, eg = E[f"real/{n}"], E[f"r28/{n}_s{s}"]
        out["energy_i"].append([n, s, er, eg, er < eg])
    for n, s, so, sn, _ in base["pairs_ii"]:
        eo, en = E[f"r29O/{n}_s{s}"], E[f"r28/{n}_s{s}"]
        out["energy_ii"].append([n, s, eo, en, eo < en])
    for k, v in clips.items():
        if k.startswith("real/") or k.startswith("r29O/"):
            fwd = base["clips"][k]["mean"]
            bwd = float(np.mean(V.surprise(model, V.prep(rev(v)))))
            out["rev"].append([k, fwd, bwd, bwd > fwd])
            print(k, round(fwd, 4), round(bwd, 4), flush=True)
    for k in out:
        print(k, f"{sum(x[-1] for x in out[k])}/{len(out[k])}", flush=True)
    json.dump(out, open(R / "runs/r34/vjepa_ctrl.json", "w"), indent=1)
    print("ctrl done")


if __name__ == "__main__":
    main()
