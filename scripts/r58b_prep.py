"""Round 58b (adds: is the failure the context channel, and does a lossless channel fix it?), inputs and collection.
Run with R52_RUN=runs/r58 (cosmos25 + cv).
  inputs   runs/r58/zones58/<vid>.npz: the round-52 tracked edit region (SAM 2 track of the surface under the added
           object's box), dilated 24 px at 640x360, resampled 81 -> 96 frames (the H3 clock), packed (key zone);
           runs/r58/inputs_R/<vid>: arm A's inputs with the SOURCE in place of B (none.mp4 = src.mp4), same caption, t_e
           8; and the token-level generated fraction of the S arm, computed as r24_h3.run does.
  collect  runs/r58/h3_<arm>/<vid>__f3_s42.npz -> runs/r58/<arm>/<vid>.npz (81 frames) for arm in argv[2:]."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402
import r51_common as C51  # noqa: E402

IDX = np.round(np.arange(96) * 80 / 95).astype(int)
CH, CW, FH, FW = 768, 1344, 24, 42


def groups_of(n_pix):
    gs = [[0], [1, 2, 3, 4]]
    for c in range((n_pix - 5) // 17):
        s = 5 + 17 * c
        b = np.linspace(s, s + 17, 6).round().astype(int)
        gs += [list(range(b[k], b[k + 1])) for k in range(5)]
    return gs


def inputs():
    import shutil
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import binary_dilation
    import r30_inputs as R30
    zd = C.O / "zones58"
    zd.mkdir(exist_ok=True)
    for vid, it in sorted(C.items().items()):
        if it["sub"] != "addcam":
            continue
        m = C51.unpack(np.load(C.O / "tracks" / f"{vid}.npz")["mask"]).astype(bool)
        z = np.stack([binary_dilation(f, iterations=24) for f in m])[IDX]          # 96 x 360 x 640
        np.savez_compressed(zd / f"{vid}.npz", zone=np.packbits(z.reshape(-1)))
        # the S arm's generated tokens (rows after the 12-frame hold, zone touched)
        n_pix = 107
        idx = np.concatenate([np.arange(96), np.full(n_pix - 96, 95)])
        gs = groups_of(n_pix)
        zz = torch.from_numpy(z[idx].astype(np.float32))[:, None]
        zz = F.adaptive_max_pool2d(F.interpolate(zz, size=(CH, CW), mode="nearest"), (FH, FW))[:, 0] > 0
        tok = torch.stack([zz[g].any(0) for g in gs])
        free = torch.tensor([max(g) >= 12 for g in gs])
        print(vid, "zone px frac %.3f" % z.mean(), "generated token frac %.3f" % (tok & free[:, None, None]).float().mean(), flush=True)
        a = C.O / "inputs_A" / vid
        d = C.O / "inputs_R" / vid
        if not (d / "meta.json").exists():
            d.mkdir(parents=True, exist_ok=True)
            s = C.src(vid)[IDX]
            R30.write(d / "none.mp4", s)
            R30.write(d / "src.mp4", s)
            shutil.copy(a / "prompt.txt", d / "prompt.txt")
            json.dump(dict(json.load(open(a / "meta.json")), arm="r58b R (source pinned, no edit)"), open(d / "meta.json", "w"))
    for arm in ("R", "S", "I"):
        o = C.O / f"h3_{arm}"
        o.mkdir(exist_ok=True)
        if not (o / "prompts_cl").exists():
            os.symlink(C.O / "h3_A/prompts_cl", o / "prompts_cl")
    print("inputs_R", len(list((C.O / "inputs_R").iterdir())), "zones", len(list(zd.iterdir())), flush=True)


def collect(arms):
    for arm in arms:
        for vid, it in C.items().items():
            p = C.O / f"h3_{arm}" / f"{vid}__f3_s42.npz"
            dst = C.O / arm / f"{vid}.npz"
            if p.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                g = np.load(p)["gen"]
                C.save(dst, g[np.round(np.arange(C.NF) * 95 / (C.NF - 1)).astype(int)])
                print("collect", arm, vid, flush=True)


if __name__ == "__main__":
    inputs() if sys.argv[1] == "inputs" else collect(sys.argv[2:])
