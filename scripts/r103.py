"""Round 103 (round 70's named next step; user 11-15 on the PCVE adds: the M route's proxy lacked the added object and its
caption invented an eight-ball): the learned track route D4g (composited, round 70: 0.223 on 43 GT adds, 0.126 on the
official 7 vs VPE 0.032) rendered by H3 through the region channel.
  condition = proxy = the D4g composite (trk_d4g_s0, 1280x720 -> 960x544, 96 frames)
  region   = where the composite differs from the source from t_e on (mean |diff| > 25, components >= 60 px, united over
             frames, dilated 25 px): the added object and every body D4g moved, at both positions
  prompt   = static round-84-style caption of the composite frame t_e + 8 (Qwen3-VL-32B), no motion words
  H3 f1, inject 0.85, seeds 42 / 2 / 3 -> runs/r70/eval_root/predictions/H3D4G_s<S> (cases without a render: the composite)
  frames / inputs / root (cosmos25); caption: r84.py with R84_OUT=runs/r103 R84_ANYFRAMES=1"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
O = R / "runs/r103"
EV = R / "runs/r70/eval_root"


def cases():
    s70 = json.load(open(R / "runs/r70/s70.json"))
    man = {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(EV / "benchmark_manifest.json"))["edits"] if e["edit_kind"] == "ADD"}
    keys = list(s70["per_case"])  # the 43 eligible cases, 'scene/case'
    keys = [k for k in keys if k.replace("/", "__") in man]
    out = {}
    for k in keys:
        kk = k.replace("/", "__")
        if kk in man:
            out[kk] = man[kk]
    return out


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def comp(e):
    return EV / "predictions/trk_d4g_s0/videos" / e["scene"] / f"{e['case_id']}.mp4"


def frames():
    (O / "frames").mkdir(parents=True, exist_ok=True)
    for i, e in cases().items():
        if not comp(e).exists():
            continue
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        v = read(comp(e))
        Image.fromarray(v[min(t_e + 8, len(v) - 1)]).resize((960, 544)).save(O / "frames" / f"{i}.jpg", quality=95)
    print("frames", len(list((O / "frames").glob("*.jpg"))), flush=True)


def inputs():
    import cv2
    from scipy import ndimage
    import r30_inputs as R30
    (O / "zones").mkdir(parents=True, exist_ok=True)
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    rep = {}
    for i, e in cases().items():
        d = O / "inputs" / i
        if (d / "meta.json").exists() or not comp(e).exists():
            continue
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        c = read(comp(e))[:96]
        s = read(EV / e["source_video"])[:96]
        T = min(len(c), len(s))
        cs = np.stack([cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in c[:T]]).astype(np.float32)
        ss = np.stack([cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in s[:T]]).astype(np.float32)
        U = np.zeros((360, 640), bool)
        for k in range(t_e, T):
            mv = np.abs(cs[k] - ss[k]).mean(-1) > 25
            lab, n = ndimage.label(mv)
            if n:
                sz = ndimage.sum(mv, lab, range(1, n + 1))
                U |= np.isin(lab, 1 + np.nonzero(sz >= 60)[0])
        zz = np.zeros((96, 360, 640), bool)
        zz[t_e:] = cv2.dilate(U.astype(np.uint8), k25) > 0
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(zz.reshape(-1)))
        v = np.stack([cv2.resize(f, (960, 544), interpolation=cv2.INTER_AREA) for f in c[:T]])
        if len(v) < 96:
            v = np.concatenate([v, np.repeat(v[-1:], 96 - len(v), 0)])
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", v)
        R30.write(d / "src.mp4", v)
        cap = O / "prompts" / f"{i}.txt"
        (d / "prompt.txt").write_text((cap.read_text() if cap.exists() else e["prompts"]["quantitative"]["en"]).strip() + "\n")
        json.dump({"pair": i, "t_e": t_e, "frames": 96, "arm": "r103 D4g + H3", "kind": "ADD"}, open(d / "meta.json", "w"))
        rep[i] = round(float(zz[-1].mean()), 3)
        print(i, "zone", rep[i], flush=True)
    json.dump(rep, open(O / "inputs.json", "w"), indent=1)


def root(seed):
    import av
    for i, e in cases().items():
        dst = EV / f"predictions/H3D4G_s{seed}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        p = O / "h3" / f"{i}__f1_s{seed}.npz"
        if not p.exists():
            if comp(e).exists():
                os.symlink(os.path.realpath(comp(e)), dst)
            continue
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            st = c.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
            st.options = {"crf": "18"}
            for f in g[:96]:
                for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in st.encode():
                c.mux(pk)
    print("root", seed, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "root":
        root(sys.argv[2])
    else:
        {"frames": frames, "inputs": inputs}[sys.argv[1]]()
