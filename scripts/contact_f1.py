"""Contact-head F1 of d4k seeds on tracks_v6 val_static / val over thresholds (pos_weight 5 shifts the calibrated
threshold to logit ln 5 = 1.61, so F1 at 0 understates the head)."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "/path/to/project/src")
import track_model as M

R = Path("/path/to/project")
dev = "cuda" if torch.cuda.is_available() else "cpu"
for split in ("val_static", "val"):
    data = M.load_split(R / "data/tracks_v6" / split)
    for s in range(3):
        net = M.load(R / f"runs/track_model/d4k_s{s}/model.pt").to(dev)
        L, Y = [], []
        with torch.no_grad():
            for i in range(0, len(data["t_e"]), 512):
                b = {k: v[i:i + 512] for k, v in data.items()}
                M.run_batch(net, b, dev)
                lg = net.last_contact_logits.cpu().numpy()
                m = b["obj_mask"][..., None] & (np.arange(96)[None, None] >= b["t_e"][:, None, None])
                L.append(lg[m]); Y.append(b["contact"][m])
        L, Y = np.concatenate(L), np.concatenate(Y)
        res = {}
        for th in (0.0, 0.8, 1.61, 2.4, 3.2):
            p = L > th
            tp, fp, fn = (p & Y).sum(), (p & ~Y).sum(), (~p & Y).sum()
            res[th] = round(2 * tp / max(2 * tp + fp + fn, 1), 3)
        print(split, f"d4k_s{s}", "F1 by threshold", res, "| best", max(res.values()), "| pos rate", round(Y.mean(), 3), flush=True)
