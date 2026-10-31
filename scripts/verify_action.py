"""Round 23 B7: independent action verifier. VideoMAE finetuned on Something-Something v2 (weights/videomae-ssv2) on 16 frames from t_e to the end,
scores restricted to the SSv2 classes that the eval labels map to. Calibration arms: target, hold (from the pairs). Generated arms: runs/b7/videos/NAME.
Usage: verify_action.py OUT_JSON ARM [ARM ...]  (target and hold are arm names). Prints top-1, mean P(true), per class."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

R = Path("/path/to/project")
sys.path[:0] = [str(R / "scripts")]
import state_score as SC  # noqa: E402
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor  # noqa: E402

MAP = {"Opening something": "Opening something", "Closing something": "Closing something",
       "Putting something into something": "Putting something into something",
       "Putting something on top of something": "Putting something onto something",
       "Dropping something on top of something": "Dropping something onto something",
       "Taking something out of something": "Taking something out of something",
       "Tearing something into pieces": "Tearing something into two pieces",
       "Folding something": "Folding something", "Unfolding something": "Unfolding something",
       "Covering something with something": "Covering something with something",
       "Plugging something into something": "Plugging something into something",
       "Unplugging something from something": "Pulling something out of something",
       "Breaking something": "Tearing something into two pieces", "Pouring something from something into something": "Pouring something into something"}


def main():
    W = R / "weights/videomae-ssv2"
    proc = VideoMAEImageProcessor.from_pretrained(W)
    model = VideoMAEForVideoClassification.from_pretrained(W, torch_dtype=torch.float32).to("cuda").eval()
    names = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    def cid(lab):
        n = MAP[lab].lower()
        if n in names:
            return names[n]
        hits = [i for k, i in names.items() if k.replace("[", "").replace("]", "") == n]
        if hits:
            return hits[0]
        raise KeyError(n)
    cls_ids = sorted({cid(k) for k in MAP})
    pos = {c: i for i, c in enumerate(cls_ids)}
    out = {}
    pairs = sorted((R / os.environ.get("EDIR", "data/pairs_state/eval")).glob("pair_*.npz"))
    for arm in sys.argv[2:]:
        rows = []
        for f in pairs:
            d = SC.load_state_pair(f)
            lab = d["meta"]["label"]
            te = d["t_e"]
            if arm in ("target", "hold"):
                v = d["target"] if arm == "target" else d["source"]
            else:
                p = R / os.environ.get("VDIR", "runs/b7/videos") / arm / f"{f.stem}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                v = SC.dec_video(z["gen"], z["off"])
            idx = np.linspace(te, len(v) - 1, 16).round().astype(int)
            x = proc(list(v[idx]), return_tensors="pt")["pixel_values"].to("cuda")
            with torch.no_grad():
                lg = model(pixel_values=x).logits[0]
            pr = torch.softmax(lg[cls_ids], 0).cpu().numpy()
            top = cls_ids[int(pr.argmax())]
            rows.append({"pair": f.stem, "label": lab, "cls": d["meta"]["cls"], "top1": int(top == cid(lab)), "p_true": float(pr[pos[cid(lab)]]),
                         "top": model.config.id2label[top], "p": {model.config.id2label[c]: round(float(pr[pos[c]]), 3) for c in cls_ids}})
        out[arm] = rows
        print(arm, len(rows), "top1 %.3f p_true %.3f" % (np.mean([r["top1"] for r in rows]), np.mean([r["p_true"] for r in rows])), flush=True)
        Path(sys.argv[1]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
