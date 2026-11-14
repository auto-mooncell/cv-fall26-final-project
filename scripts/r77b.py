"""Round 77 amendment: the R0 condition must remove the SAME target the rest of the pipeline deletes. Oracle target
identity = the source track with no GT partner a few frames after the edit frame (oracle_sprites.match); its source
masks (640x360, dilated) drive MiniMax-Remover. Cases where round 75's resolver already removed that body keep their
round-77 renders; the others are re-rendered (QZ85s / G85s) with the corrected condition.
  oracle        (CPU)       -> runs/r77/oracle.json, runs/r77/omasks/<id>.npz
  remove        (cosmos25)  -> runs/r77/R0s/<id>.mp4 (1280x720) for the cases that differ
  prep2         (CPU)       -> runs/r77/inputs_QZs/<id>, inputs_Gs/<id>
  root2 ARM     (CPU)       -> predictions/s2_<ARM>s: re-rendered cases + links to s2_<ARM>r for the others"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
BM = R / "data/benchmarks/PCVE-RigidBench-full"
ER = R / "runs/r55/eval_root"
O = R / "runs/r77"


def deletes():
    return {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"] if e["edit_kind"] == "DELETE"}


def oracle():
    import oracle_sprites as OS
    import tracks as TR
    res = {}
    (O / "omasks").mkdir(parents=True, exist_ok=True)
    for i, e in deletes().items():
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        gts = sorted(OS.CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
        srcs = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                      key=lambda f: -len({k.split('__')[0] for k in np.load(f).files}))
        if not gts or not srcs:
            res[i] = {"oracle": None, "why": "no cache"}
            continue
        gt, st = TR.dedupe(OS.tracks(gts[0])), TR.dedupe(OS.tracks(srcs[0]))
        T = len(next(iter(st.values()))["uv"])
        f = min(t_e + int(__import__("os").environ.get("R77_F", "4")), T - 1)
        pair = OS.match(gt, st, f=f, max_px=25.0)
        used = {v for v in pair.values() if v is not None}
        cand = [n for n in st if n not in used and st[n]["area"][t_e] > 0]
        if len(cand) != 1:
            res[i] = {"oracle": None, "why": f"unpaired source tracks {cand}"}
            continue
        n = cand[0]
        uv = st[n]["uv"][t_e]
        r75 = R / "runs/r75/masks" / f"{i}.npz"
        same = None
        if r75.exists():
            z = np.load(r75)
            m = np.unpackbits(z["m"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
            ys, xs = np.nonzero(m[t_e])
            if len(xs):
                same = bool(np.hypot(xs.mean() - uv[0], ys.mean() - uv[1]) < 25)
        res[i] = {"oracle": n, "uv_te": [float(uv[0]), float(uv[1])], "r75_same": same}
        if same is not True:
            np.savez_compressed(O / "omasks" / f"{i}.npz", m=np.packbits(st[n]["mask"]), shape=np.array(st[n]["mask"].shape), t_e=t_e)
        print(i, res[i], flush=True)
    json.dump(res, open(O / "oracle.json", "w"), indent=1)


def remove():
    import cv2
    import torch
    from PIL import Image
    import r66
    import r75
    sys.path.insert(0, str(R / "third_party/MiniMax-Remover"))
    WTS = R / "weights/minimax-remover"
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(WTS / "transformer"), torch_dtype=torch.float16),
                                    vae=AutoencoderKLWan.from_pretrained(str(WTS / "vae"), torch_dtype=torch.float16),
                                    scheduler=UniPCMultistepScheduler.from_pretrained(str(WTS / "scheduler"))).to("cuda")
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    man = deletes()
    (O / "R0s").mkdir(parents=True, exist_ok=True)
    for f in sorted((O / "omasks").glob("*.npz")):
        i = f.stem
        dst = O / "R0s" / f"{i}.mp4"
        if dst.exists():
            continue
        e = man[i]
        src, fps = r75.read(BM / e["source_video"])
        T = len(src)
        z = np.load(f)
        m = np.unpackbits(z["m"], axis=-1)[..., : int(z["shape"][1] * z["shape"][2])] if z["m"].ndim == 2 else None
        mm = np.unpackbits(z["m"]).reshape(-1)[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool) if m is None else \
            m.reshape(z["shape"]).astype(bool)
        t_e = int(z["t_e"])
        md = np.zeros((T, 720, 1280), bool)
        for t in range(t_e, min(T, len(mm))):
            md[t] = cv2.dilate(cv2.resize(mm[t].astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST), k) > 0
        NF = ((T - 1 + 3) // 4) * 4 + 1
        idx = [min(t, T - 1) for t in range(NF)]
        img = torch.from_numpy(np.stack([np.asarray(Image.fromarray(src[q]).resize((832, 480), Image.BICUBIC)) for q in idx])).float() / 127.5 - 1.0
        mk = torch.from_numpy(np.stack([np.asarray(Image.fromarray(md[q].astype(np.uint8) * 255).resize((832, 480), Image.NEAREST)) > 127
                                        for q in idx])[..., None].astype(np.float32))
        out = pipe(images=img, masks=mk, num_frames=NF, height=480, width=832, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        rem = r66.rs((np.asarray(out)[:T] * 255).round().clip(0, 255).astype(np.uint8), 1280, 720)
        comp = src.copy()
        for t in range(T):
            if md[t].any():
                a = cv2.GaussianBlur(md[t].astype(np.float32), (0, 0), 4)[..., None]
                comp[t] = (a * rem[t] + (1 - a) * src[t]).round().clip(0, 255).astype(np.uint8)
        r66.write(dst, comp, fps, "12")
        print(i, "R0s written", flush=True)


def prep2():
    import r66
    SRC = {"QZs": R / "runs/r60/inputs_QZ", "Gs": R / "runs/r55d/inputs_G"}
    n = 0
    for f in sorted((O / "R0s").glob("*.mp4")):
        i = f.stem
        v, _ = r66.read(f)
        small = r66.rs(v[:96], 960, 544)
        for arm, src in SRC.items():
            d = src / i
            if not (d / "src.mp4").exists():
                continue
            o = O / f"inputs_{arm}" / i
            o.mkdir(parents=True, exist_ok=True)
            r66.write(o / "none.mp4", small, 24.0, "10")
            for g in ("src.mp4", "prompt.txt", "meta.json"):
                if not (o / g).exists():
                    os.symlink(os.path.realpath(d / g), o / g)
            n += 1
    print("prepared", n, flush=True)


def root2(arm):
    import r77
    man = deletes()
    redo = {f.stem for f in (O / "R0s").glob("*.mp4")}
    r77.O = O
    for i, e in man.items():
        dst = ER / f"predictions/s2_{arm}s/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if i in redo:
            continue  # written by r77.root below
        old = ER / f"predictions/s2_{arm}r/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if old.exists():
            os.symlink(os.path.realpath(old), dst)
    # re-rendered cases
    import numpy as _np  # noqa: F401
    r77.root.__globals__["O"] = O
    src_dir = O / f"h3_{arm}s"
    for i in redo:
        e = man[i]
        p = src_dir / f"{i}__f1_s42.npz"
        dst = ER / f"predictions/s2_{arm}s/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if not p.exists() or dst.exists():
            continue
        import av
        from PIL import Image
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            stv = c.add_stream("libx264", rate=24)
            stv.width, stv.height, stv.pix_fmt = 1280, 720, "yuv420p"
            stv.options = {"crf": "18"}
            for fr in g[:96]:
                for pk in stv.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(fr).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in stv.encode():
                c.mux(pk)
    print(arm, "done", flush=True)


if __name__ == "__main__":
    {"oracle": oracle, "remove": remove, "prep2": prep2, "root2": lambda: root2(sys.argv[2])}[sys.argv[1]]()
