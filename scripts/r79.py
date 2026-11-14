"""Round 79: rebuild the DELETE proxy (the video injected at sigma 0.85 inside the region). Round 60's proxy pasted
source sprites along the predicted paths over a median clean plate: a body that stays still in the source is baked into
that plate (ball_box_rebound: the football), and a toppling body's sprite is pasted on top of its own fall (domino cross).
Proxy v2, same predicted paths (runs/r60/pred) and the same target as the condition video (runs/r77/oracle.json):
  background = MiniMax-Remover on the source with EVERY tracked body masked from the edit frame on;
  body whose predicted position stays within 4 px of its source position -> its source pixels at that frame;
  body whose predicted path differs -> the source frame where it was nearest the predicted position (pose donor),
  translated to the predicted centroid; the deleted target is never pasted. Frames before the edit frame: the source.
  build  (cosmos25 + MiniMax) -> runs/r79/inputs_QZv/<id>/{src.mp4 = proxy v2 at 960x544, none.mp4 = round-77 condition}"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
BM = R / "data/benchmarks/PCVE-RigidBench-full"
O = R / "runs/r79"


def build():
    import cv2
    import torch
    from PIL import Image
    import oracle_sprites as OS
    import r60
    import r66
    import tracks as TR
    sys.path.insert(0, str(R / "third_party/MiniMax-Remover"))
    WTS = R / "weights/minimax-remover"
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(WTS / "transformer"), torch_dtype=torch.float16),
                                    vae=AutoencoderKLWan.from_pretrained(str(WTS / "vae"), torch_dtype=torch.float16),
                                    scheduler=UniPCMultistepScheduler.from_pretrained(str(WTS / "scheduler"))).to("cuda")
    orc = json.load(open(R / "runs/r77/oracle.json"))
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    rep = {}
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "DELETE":
            continue
        o = O / "inputs_QZv" / i
        if (o / "src.mp4").exists():
            continue
        pf = R / "runs/r60/pred" / f"{i}.npz"
        cond = next((p for p in (R / "runs/r77/inputs_QZs" / i / "none.mp4", R / "runs/r77/inputs_QZr" / i / "none.mp4") if p.exists()), None)
        if not pf.exists() or cond is None:
            rep[i] = "no pred or no condition"
            print(i, rep[i], flush=True)
            continue
        srcs = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                      key=lambda f: -len({k.split('__')[0] for k in np.load(f).files}))
        st = TR.dedupe(OS.tracks(srcs[0]))
        src, fps = r66.read(BM / e["source_video"])
        T = min(len(src), 96)
        src = src[:T]
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        pz = np.load(pf)
        pred = {k: pz[k][:T] for k in pz.files}
        tgt = orc.get(i, {}).get("oracle")
        M = {n: np.stack([cv2.resize(st[n]["mask"][t].astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
                          for t in range(T)]) for n in st}
        U = {n: TR.fill(st[n]["uv"])[:T] for n in st}
        # background: every tracked body removed from t_e on
        allm = np.zeros((T, 720, 1280), bool)
        for n in st:
            allm |= M[n]
        md = np.stack([cv2.dilate(x.astype(np.uint8), k31) > 0 if t >= t_e else np.zeros_like(x) for t, x in enumerate(allm)])
        NF = ((T - 1 + 3) // 4) * 4 + 1
        idx = [min(t, T - 1) for t in range(NF)]
        img = torch.from_numpy(np.stack([np.asarray(Image.fromarray(src[q]).resize((832, 480), Image.BICUBIC)) for q in idx])).float() / 127.5 - 1.0
        mk = torch.from_numpy(np.stack([np.asarray(Image.fromarray(md[q].astype(np.uint8) * 255).resize((832, 480), Image.NEAREST)) > 127
                                        for q in idx])[..., None].astype(np.float32))
        out = pipe(images=img, masks=mk, num_frames=NF, height=480, width=832, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        bg = r66.rs((np.asarray(out)[:T] * 255).round().clip(0, 255).astype(np.uint8), 1280, 720)
        prox = src.copy()
        used = {}
        for t in range(t_e, T):
            a = cv2.GaussianBlur(md[t].astype(np.float32), (0, 0), 4)[..., None]
            fr = (a * bg[t] + (1 - a) * src[t]).astype(np.float32)
            order = sorted(st, key=lambda n: (U[n][t, 1] if not np.isnan(U[n][t, 1]) else -1))  # back to front
            for n in order:
                if n == tgt or n not in pred:
                    continue
                p = pred[n][t]
                if np.isnan(p[0]):
                    continue
                d = float(np.linalg.norm(p - U[n][t])) if not np.isnan(U[n][t, 0]) else 1e9
                if d < 4.0:
                    u, off = t, np.zeros(2)
                    how = "src"
                else:
                    cand = [q for q in range(T) if M[n][q].sum() > 30 and not np.isnan(U[n][q, 0])]
                    if not cand:
                        continue
                    dd = np.array([np.linalg.norm(U[n][q] - p) + (0.0 if q <= t else 0.5) for q in cand])
                    u = cand[int(dd.argmin())]
                    off = p - U[n][u]
                    how = "donor"
                used.setdefault(n, {"src": 0, "donor": 0})[how] += 1
                Mtr = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
                dm = cv2.warpAffine(cv2.erode(M[n][u].astype(np.uint8), k3), Mtr, (1280, 720), flags=cv2.INTER_NEAREST)
                im = cv2.warpAffine(src[u], Mtr, (1280, 720), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                al = cv2.GaussianBlur(dm.astype(np.float32), (0, 0), 1.2)[..., None]
                fr = al * im + (1 - al) * fr
            prox[t] = fr.round().clip(0, 255).astype(np.uint8)
        o.mkdir(parents=True, exist_ok=True)
        small = r66.rs(prox, 960, 544)
        r66.write(o / "src.mp4", small, 24.0, "10")
        r66.write(o / "proxy_720.mp4", prox, 24.0, "14")
        if not (o / "none.mp4").exists():
            os.symlink(os.path.realpath(cond), o / "none.mp4")
        for g in ("prompt.txt", "meta.json"):
            if not (o / g).exists():
                os.symlink(os.path.realpath(R / "runs/r60/inputs_QZ" / i / g), o / g)
        rep[i] = {"target": tgt, "bodies": used}
        print(i, rep[i], flush=True)
    json.dump(rep, open(O / "build.json", "w"), indent=1)


def root():
    import av
    from PIL import Image
    import r60
    for i, e in r60.manifest().items():
        if e["edit_kind"] != "DELETE":
            continue
        arm = os.environ.get("R79_ARM", "QZ85v")
        p = O / f"h3_{arm}" / f"{i}__f1_s42.npz"
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():  # no v2 input for this case: same video as the arm it is compared with
            old = R / f"runs/r55/eval_root/predictions/s2_{os.environ.get('R79_BASE', 'QZ85s')}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if old.exists():
                os.symlink(os.path.realpath(old), dst)
            continue
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            s = c.add_stream("libx264", rate=24)
            s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"
            s.options = {"crf": "18"}
            for f in g[:96]:
                for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
    print("root done", flush=True)


if __name__ == "__main__":
    {"build": build, "root": root}[sys.argv[1]]()
