"""Round 51 baseline VOID (netflix/void-model, Apache-2.0; pass 1 = CogVideoX-Fun-5B-InP + void_pass1 weights, as in
scripts/void_plates.py), removals only (12 edits). Input: the original 4 s window (96 -> 85 frames, 672x384) and a
quadmask per frame: 0 = the removed object (its SAM 2.1 track in the original, dilated 15 px), 127 = affected region (the
key object's track in the original plus the vacated box, dilated 25 px; generous, in place of VOID's Gemini step, which
would send the frames to an external service), 63 = overlap, 255 = keep. Prompt = the item's state line (the scene after
the removal). Seeds 42 / 2 / 3.
  prep     (cosmos25 + cv headless)  runs/r51/void_in/<id>/{input_video.mp4, quadmask_0.mp4, prompt.json}
  infer S  (VOID env)                pass 1 with seed S -> runs/r51/void_out/s<S>/<id>-fg=-1*.mp4 (claims per id)
  collect  (cosmos25)                -> runs/r51/void/<id>__s<S>.npz"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "scripts"))
WI, WO = ROOT / "runs/r51/void_in", ROOT / "runs/r51/void_out"
NF, VW, VH, VFPS = 85, 672, 384, 21


def prep():
    import cv2
    import numpy as np
    import r51_common as C
    for i, v in C.items().items():
        if v["kind"] != "remove":
            continue
        d = WI / i
        p = C.O / "tracks" / "orig" / f"{i}__s0.npz"
        if (d / "quadmask_0.mp4").exists() or not p.exists():
            continue
        t = np.load(p)
        src = C.src(v)
        rem = C.unpack(t["removed__mask"])
        # REGION items (P130rm, P141rm) have no key track (the falling object is not in view at frame 11): the affected
        # region is then the vacated box dilated by 80 px instead of the key's path
        key = C.unpack(t["key__mask"]) if "key__mask" in t.files else np.zeros_like(rem)
        big = np.ones((161, 161), np.uint8) if "key__mask" not in t.files else None
        x0, y0, x1, y1 = v["box"]
        idx = np.round(np.linspace(0, 95, NF)).astype(int)
        frames, masks = [], []
        k15, k25 = np.ones((31, 31), np.uint8), np.ones((51, 51), np.uint8)
        Hp = Path(v["rdir"]) / "edit" / v["item"] / "H.npy"  # 11-16: fixed-camera sets (round 69) have no H.npy
        H = np.load(Hp) if v["round"] != "r49" and Hp.exists() else None
        if H is not None:  # 11-17: singular frames (round-73 WB clips) take the nearest valid homography
            H = np.array(H, dtype=np.float64)
            bad = [k for k in range(len(H)) if not np.isfinite(H[k]).all() or abs(np.linalg.det(H[k])) < 1e-9]
            good = [k for k in range(len(H)) if k not in bad]
            for k in bad:
                H[k] = H[min(good, key=lambda j: abs(j - k))] if good else np.eye(3)
        for k in idx:
            r = cv2.resize(rem[k].astype(np.uint8), (960, 544), interpolation=cv2.INTER_NEAREST)
            r = cv2.dilate(r, k15) > 0
            a = np.zeros((544, 960), np.uint8)
            for kk in range(k, 96):                      # the key object's path from this frame on
                a |= cv2.resize(key[kk].astype(np.uint8), (960, 544), interpolation=cv2.INTER_NEAREST)
            box = np.zeros((544, 960), np.uint8)
            if H is None:
                box[y0:y1, x0:x1] = 1
            else:
                c = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
                q = H[k] @ c
                cv2.fillPoly(box, [np.round((q[:2] / q[2]).T).astype(np.int32)], 1)
            a = cv2.dilate(a | box, big if big is not None else k25) > 0
            q4 = np.full((544, 960), 255, np.uint8)
            q4[a] = 127
            q4[r] = 0
            q4[r & a] = 63
            frames.append(cv2.resize(src[k], (VW, VH), interpolation=cv2.INTER_AREA))
            masks.append(cv2.resize(q4, (VW, VH), interpolation=cv2.INTER_NEAREST))
        d.mkdir(parents=True, exist_ok=True)
        for name, arr, rgb in (("input_video.mp4", frames, True), ("quadmask_0.mp4", masks, False)):
            w = cv2.VideoWriter(str(d / name), cv2.VideoWriter_fourcc(*"mp4v"), VFPS, (VW, VH))
            for f in arr:
                w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR) if rgb else cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
            w.release()
        (d / "prompt.json").write_text(json.dumps({"bg": v["state"]}))
        print("prep", i, flush=True)


def infer(seed):
    import importlib.util
    repo = ROOT / "third_party/VOID"
    sys.path.insert(0, str(repo))
    os.environ["HF_HUB_OFFLINE"] = "1"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    native = load("void_p1", repo / "inference/cogvideox_fun/predict_v2v.py")
    cfg = load("void_cfg", repo / "config/quadmask_cogvideox.py").get_config()
    cfg.system.gpu_memory_mode = "model_full_load"
    cfg.video_model.model_name = str(ROOT / "weights/CogVideoX-Fun-V1.5-5b-InP")
    cfg.video_model.transformer_path = str(ROOT / "weights/VOID/void_pass1.safetensors")
    cfg.data.data_rootdir = str(WI)
    prof = os.environ.get("R51_PROFILE_IDS")
    out = (ROOT / "runs/r51/profile/void") if prof else WO / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg.experiment.save_path = str(out)
    cfg.experiment.skip_if_exists = True
    cfg.system.seed = seed
    pipe = vae = gen = None
    names = sorted(p.name for p in WI.iterdir() if (p / "quadmask_0.mp4").exists())
    if prof:
        names = [n for n in names if n in prof.split()]
    for n in names:
        t0 = time.time()
        claim = out / f"{n}.claim"
        if any(out.glob(f"{n}-fg=*.mp4")):
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if pipe is None:
            pipe, vae, gen = native.load_pipeline(cfg)
        native.run_inference(cfg, pipe, vae, gen, n, [-1])
        print("done", n, seed, f"{time.time() - t0:.1f} s", flush=True)


def collect():
    import numpy as np
    import r51_common as C
    (C.O / "void").mkdir(parents=True, exist_ok=True)
    for s in C.SEEDS:
        for p in sorted((WO / f"s{s}").glob("*-fg=*.mp4")):
            if "_tuple" in p.name:
                continue
            i = p.name.split("-fg=")[0]
            dst = C.O / "void" / f"{i}__s{s}.npz"
            if not dst.exists():
                g = C.read(p)
                C.save(dst, g, len(g))
                print("collect", i, s, g.shape, flush=True)


if __name__ == "__main__":
    {"prep": prep, "infer": lambda: infer(int(sys.argv[2])), "collect": collect}[sys.argv[1]]()
