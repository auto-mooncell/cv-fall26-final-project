"""Round 21: background under a resting object O from VOID (object removal), instead of Telea inpainting.

The reverse pairs erase O from the source. A blocker never moves inside the clip (nor anywhere in the Perception Test
video), so the median plate has no filmed pixels under it and Telea filled them with radial smears ("fans") in about
half of the pairs. Here VOID pass 1 (CogVideoX-Fun-5B-InP + VOID weights) removes O from the clip; the temporal
median of its output inside O's resting region becomes the plate there.
usage:
  prep    PY=project python  scripts/void_plates.py prep  PAIR_DIR      (inputs for every (clip, O) of the pairs)
  infer   VOID env python    scripts/void_plates.py infer [SHARD NSH]   (pass 1, model loaded once)
  collect PY=project python  scripts/void_plates.py collect             (-> runs/void_plates/plates/<clip>__<O>.npz)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path("/path/to/project")
WD = ROOT / "runs/void_plates"
NF, VW, VH, VFPS = 85, 672, 384, 12


def keys(pair_dir):
    import numpy as np
    out = {}
    for f in sorted(Path(pair_dir).glob("*.npz")):
        m = json.loads(bytes(np.load(f)["meta"]).decode())
        out[f"{m['clip']}__{m['object']}"] = (m["clip"], m["object"], m["t_contact_src"])
    return out


def prep(pair_dir):
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_pcve_paste as E
    import eval_real as ER
    import oracle_sprites as O
    man = {c["id"]: c for c in json.loads((ER.REAL / "manifest.json").read_text())["clips"]}
    for key, (clip, ob, tc) in keys(pair_dir).items():
        d = WD / "input" / key
        if (d / "quadmask_0.mp4").exists():
            continue
        c = man[clip]
        video = E.read(ER.REAL / c["clip"])
        H, W = video.shape[1:3]
        raw = O.tracks(ER.REAL / "tracks_v3" / f"{clip}.npz")[ob]
        fps = float(c["fps"])
        end = min(len(video) - 1, len(raw["area"]) - 1, len(raw["mask"]) - 1, int(c.get("t_free", 10 ** 6)))  # tracks can be a frame short
        idx = np.minimum(np.round(np.arange(0, end + 1, fps / VFPS)).astype(int), end)[:NF]
        idx = np.r_[idx, np.full(NF - len(idx), idx[-1])]  # pad with the last frame (VOID takes 85)
        frames, masks = [], []
        for t in idx:
            m = O.full(raw["mask"][t], W, H).astype(np.uint8) if raw["area"][t] > 0 else np.zeros((H, W), np.uint8)
            m = cv2.dilate(m, np.ones((21, 21), np.uint8))
            frames.append(cv2.resize(video[t], (VW, VH), interpolation=cv2.INTER_AREA))
            masks.append(np.where(cv2.resize(m, (VW, VH), interpolation=cv2.INTER_NEAREST) > 0, 0, 255).astype(np.uint8))
        d.mkdir(parents=True, exist_ok=True)
        for name, arr, rgb in (("input_video.mp4", frames, True), ("quadmask_0.mp4", masks, False)):
            w = cv2.VideoWriter(str(d / name), cv2.VideoWriter_fourcc(*"mp4v"), VFPS, (VW, VH))
            for a in arr:
                w.write(cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if rgb else cv2.cvtColor(a, cv2.COLOR_GRAY2BGR))
            w.release()
        (d / "prompt.json").write_text(json.dumps({"bg": "A static indoor scene filmed by a fixed camera; the object is removed and the surface behind it is visible."}))
        (d / "meta.json").write_text(json.dumps({"clip": clip, "object": ob, "idx": idx.tolist(), "t_contact_src": tc}))
        print("prep", key, flush=True)


def infer(shard, nsh):
    import importlib.util
    import torch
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
    cfg.data.data_rootdir = str(WD / "input")
    cfg.experiment.save_path = str(WD / "pass1")
    cfg.experiment.skip_if_exists = True
    cfg.system.seed = 42
    names = sorted(p.name for p in (WD / "input").iterdir() if (p / "quadmask_0.mp4").exists())[shard::nsh]
    pipe, vae, gen = native.load_pipeline(cfg)
    for n in names:
        native.run_inference(cfg, pipe, vae, gen, n, [-1])
        print("done", n, flush=True)


def collect():
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_pcve_paste as E
    (WD / "plates").mkdir(parents=True, exist_ok=True)
    for d in sorted((WD / "input").iterdir()):
        outs = [p for p in (WD / "pass1").glob(f"{d.name}-fg=-1*.mp4") if "_tuple" not in p.name]
        if not outs:
            continue
        meta = json.loads((d / "meta.json").read_text())
        gen = E.read(outs[0])[:NF]
        qm = E.read(d / "quadmask_0.mp4")[..., 0] < 128
        idx = np.array(meta["idx"])
        rest = idx < meta["t_contact_src"]  # O resting at its start spot
        if rest.sum() < 3:
            continue
        reg = qm[: len(gen)][rest[: len(gen)]].mean(0) > 0.5  # O's resting region (most pre-contact frames)
        med = np.median(gen[rest[: len(gen)]], axis=0).astype(np.uint8)
        H, W = 720, 1280
        np.savez_compressed(WD / "plates" / f"{d.name}.npz",
                            plate=cv2.resize(med, (W, H), interpolation=cv2.INTER_CUBIC),
                            region=cv2.resize(reg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool))
        print("plate", d.name, int(reg.sum()), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prep":
        prep(sys.argv[2])
    elif mode == "infer":
        infer(int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    else:
        collect()
