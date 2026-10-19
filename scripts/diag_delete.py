"""Where does the delete error come from? val_delete, joint model vs null, split by affected / unaffected objects."""
import sys, numpy as np, torch
sys.path.insert(0, "/path/to/project/src")
import track_model as M
from pathlib import Path
torch.set_num_threads(8)
net = M.load(Path("/path/to/project/runs/track_model/ops_s1/model.pt"))
d = M.load_split(Path("/path/to/project/data/tracks_v4/val_delete"))
N = 2000
b = {k: v[:N] for k, v in d.items()}
with torch.no_grad():
    po, _ = M.run_batch(net, b, "cpu")
pred = po.numpy() * M.W_REF
src = M.interp_fill(b["src_uv"]); tgt = b["tgt_uv"]
T = src.shape[2]
rows = {"affected": [[], []], "unaffected": [[], []], "deleted_self": [[], []]}
moved_before_te = []
for i in range(N):
    te, k = int(b["t_e"][i]), int(b["op_obj"][i])
    for j in range(src.shape[1]):
        if not b["obj_mask"][i, j]:
            continue
        g = tgt[i, j, te:]; ok = ~np.isnan(g[:, 0])
        if j == k or not ok.any():
            continue
        dev = np.linalg.norm(g[ok] - src[i, j, te:][ok], axis=1)
        key = "affected" if dev.max() > 5 else "unaffected"
        rows[key][0].append(np.linalg.norm(pred[i, j, te:][ok] - g[ok], axis=1).mean())
        rows[key][1].append(dev.mean())
for key, (e, n0) in rows.items():
    if e:
        print(f"{key:12s} n={len(e)} model err {np.mean(e):6.1f}px  null err {np.mean(n0):6.1f}px  (pes {1 - np.sum(e) / max(np.sum(n0), 1e-9):+.3f})")
# do affected objects in the source actually get hit by the deleted object? (source contact check)
hit = 0; tot = 0
for i in range(N):
    te, k = int(b["t_e"][i]), int(b["op_obj"][i])
    for j in range(src.shape[1]):
        if not b["obj_mask"][i, j] or j == k:
            continue
        g = tgt[i, j, te:]; ok = ~np.isnan(g[:, 0])
        if not ok.any() or np.linalg.norm(g[ok] - src[i, j, te:][ok], axis=1).max() <= 5:
            continue
        tot += 1
        dd = np.linalg.norm(src[i, j, te:] - src[i, k, te:], axis=1) - b["r_px"][i, j] - b["r_px"][i, k]
        hit += int(np.nanmin(dd) < 0.3 * (b["r_px"][i, j] + b["r_px"][i, k]))
print(f"affected objects whose source track touches the deleted object after t_e: {hit}/{tot}")
