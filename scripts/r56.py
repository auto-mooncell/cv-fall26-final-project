"""Round 56: VOID's own showcase clips (third_party/VOID/sample; removal of an object together with the effects it caused).
Six clips with a released quadmask (trampoline has none: its affected region would need VOID's Gemini stage).
  data    (cosmos25)   runs/r56/void_in/<clip>/{input_video.mp4, quadmask_0.mp4, prompt.json} (links to the release, as the
                       authors run them) and runs/r56/src/<clip>.npy: the first 4 s on the 24 fps clock (each 12 fps frame
                       twice; clips under 4 s hold their last frame), centre-cropped to 960:544 and resized to 960x544
  vlm     (cosmos25)   Qwen3-VL-32B: the removed object's box on frame 0 (none for ducky-float: the press is not in frame 0)
                       and the layer text from 8 source frames + the instruction (the round-55 prompt) -> runs/r56/vlm.json
  qedit   (artref312)  Qwen-Image removes the boxed object on frame 0 -> runs/r56/qedit/<clip>.png
  inputs  (cosmos25)   Qwen3-VL caption of the edited frame 0; runs/r56/inputs_{S,L}/<clip>/{none.mp4, src.mp4, prompt.txt,
                       meta.json}: none = source with the Qwen edit inside the dilated box at every frame (static), t_e = 0;
                       S = caption + instruction, L = caption + layer text
  void S  (VOID env)   pass 1 on runs/r56/void_in, seed S -> runs/r56/void_out/s<S>
  collect (cosmos25)   VOID mp4 -> runs/r56/void/<clip>__s<S>.npz (first 4 s on the 24 fps clock, 360x640)"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r56"
SAMPLE = R / "third_party/VOID/sample"
sys.path.insert(0, str(R / "scripts"))
W, H = 960, 544
SEEDS = (42, 2, 3)
# removed object (VOID README / prompt) and whether it is visible on frame 0
CLIPS = {"BigBen": ("the Big Ben clock tower", True), "ducky-float": ("the hydraulic press", False),
         "lime": ("the glass of red drink", True), "moving_ball": ("the rubber duck", True),
         "pillow": ("the kettlebell", True), "spinner": ("the hands", True)}
CAP = ("Describe this scene for a video generator in 1-2 plain sentences: the setting and every object with its colour and "
       "position. Do not describe motion or the camera.")


def instruction(c):
    return f"Remove {CLIPS[c][0]}."


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def fit(f):
    h, w = f.shape[:2]
    if w / h > W / H:
        cw = round(h * W / H)
        f = f[:, (w - cw) // 2:(w - cw) // 2 + cw]
    else:
        ch = round(w * H / W)
        f = f[(h - ch) // 2:(h - ch) // 2 + ch]
    return np.asarray(Image.fromarray(f).resize((W, H), Image.LANCZOS))


def data():
    for c in CLIPS:
        d = O / "void_in" / c
        d.mkdir(parents=True, exist_ok=True)
        q = SAMPLE / c / "quadmask_0.mp4"
        q = q if q.exists() else SAMPLE / c / "trimask_quadmask.mp4"
        for name, src in (("input_video.mp4", SAMPLE / c / "input_video.mp4"), ("quadmask_0.mp4", q),
                          ("prompt.json", SAMPLE / c / "prompt.json")):
            if not (d / name).exists():
                os.symlink(src, d / name)
        p = O / "src" / f"{c}.npy"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            v = read(SAMPLE / c / "input_video.mp4")
            idx = np.minimum(np.arange(96) // 2, len(v) - 1)
            np.save(p, np.stack([fit(v[k]) for k in idx]))
        print("data", c, flush=True)


def src(c):
    return np.load(O / "src" / f"{c}.npy")


def vlm():
    import r31_predict as P
    p = O / "vlm.json"
    out = json.load(open(p)) if p.exists() else {}
    m = P.VLM("qwen3vl")
    for c, (obj, vis) in CLIPS.items():
        if c in out:
            continue
        s = src(c)
        r = {"bbox": None}
        if vis:
            t = m.ask([Image.fromarray(s[0])], f'Output only the bounding box of {obj} in this image as JSON: '
                      '{"bbox_2d": [x1, y1, x2, y2]} (0-1000 coordinates).', max_new=60)
            g = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", t)
            r["bbox"] = [round(float(g.group(k + 1)) * (W if k % 2 == 0 else H) / 1000) for k in range(4)] if g else None
        ks = np.round(np.linspace(0, 95, 8)).astype(int)
        r["layer"] = m.ask([Image.fromarray(s[k]).resize((640, 363)) for k in ks],
                           f'These are 8 frames, in time order, of a 4-second video. An edit is applied: "{instruction(c)}" '
                           "Write 1-3 plain sentences describing what physically happens in the EDITED video: which objects "
                           "move differently from the original, how (direction, speed, whether they hit, stop, bounce, fall or "
                           "slide), and where they end up. Use the object names. Do not mention the edit or the original.",
                           max_new=160)
        out[c] = r
        json.dump(out, open(p, "w"), indent=1)
        print(c, r["bbox"], "|", r["layer"], flush=True)


def qedit():
    import torch
    import r37_run as R37
    from diffusers import QwenImage21Pipeline
    vl = json.load(open(O / "vlm.json"))
    d = O / "qedit"
    d.mkdir(parents=True, exist_ok=True)
    pipe = None
    for c, (obj, _) in CLIPS.items():
        b = vl[c]["bbox"]
        if (d / f"{c}.png").exists() or not b:
            continue
        if pipe is None:
            pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
            pipe.set_progress_bar_config(disable=True)
        big = Image.fromarray(src(c)[0]).resize((1280, 725), Image.LANCZOS)
        k = 1280 / W
        ImageDraw.Draw(big).rectangle([b[0] * k, b[1] * k, b[2] * k, b[3] * k], outline=(255, 0, 0), width=4)
        out = pipe(prompt=f"Remove {obj} inside the red rectangle and show what is behind it there." + R37.KEEP,
                   image=big, num_inference_steps=40, generator=torch.Generator("cuda").manual_seed(42)).images[0]
        out.convert("RGB").resize((W, H), Image.LANCZOS).save(d / f"{c}.png")
        print("qedit", c, flush=True)


def inputs():
    import cv2
    import r30_inputs as R30
    import r31_predict as P
    vl = json.load(open(O / "vlm.json"))
    vm = None
    for c in CLIPS:
        s = src(c)
        n = s.copy()
        b = vl[c]["bbox"]
        if b:
            ed = np.asarray(Image.open(O / "qedit" / f"{c}.png").convert("RGB"))
            m = np.zeros((H, W), np.uint8)
            m[max(0, b[1] - 8):b[3] + 8, max(0, b[0] - 8):b[2] + 8] = 1
            m = cv2.GaussianBlur(m.astype(np.float32), (9, 9), 0)[..., None]
            n[:] = (m * ed + (1 - m) * s).round().clip(0, 255).astype(np.uint8)
        if "caption" not in vl[c]:
            vm = vm or P.VLM("qwen3vl")
            vl[c]["caption"] = vm.ask([Image.fromarray(n[0])], CAP, max_new=100)
            json.dump(vl, open(O / "vlm.json", "w"), indent=1)
        for arm, text in (("S", instruction(c)), ("L", vl[c]["layer"])):
            d = O / f"inputs_{arm}" / c
            d.mkdir(parents=True, exist_ok=True)
            R30.write(d / "none.mp4", n)
            R30.write(d / "src.mp4", s)
            (d / "prompt.txt").write_text(vl[c]["caption"].strip() + " " + text.strip())
            json.dump({"pair": c, "t_e": 0, "frames": 96, "arm": f"r56 {arm}", "kind": "remove"}, open(d / "meta.json", "w"))
        print("inputs", c, "|", vl[c]["caption"], flush=True)


def void(seed):
    import importlib.util
    repo = R / "third_party/VOID"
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
    cfg.video_model.model_name = str(R / "weights/CogVideoX-Fun-V1.5-5b-InP")
    cfg.video_model.transformer_path = str(R / "weights/VOID/void_pass1.safetensors")
    cfg.data.data_rootdir = str(O / "void_in")
    out = O / "void_out" / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg.experiment.save_path = str(out)
    cfg.experiment.skip_if_exists = True
    cfg.system.seed = seed
    pipe = vae = gen = None
    for n in CLIPS:
        t0 = time.time()
        if any(out.glob(f"{n}-fg=*.mp4")):
            continue
        try:
            os.close(os.open(out / f"{n}.claim", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if pipe is None:
            pipe, vae, gen = native.load_pipeline(cfg)
        native.run_inference(cfg, pipe, vae, gen, n, [-1])
        print("done", n, seed, f"{time.time() - t0:.1f} s", flush=True)


def collect():
    d = O / "void"
    d.mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        for p in sorted((O / "void_out" / f"s{s}").glob("*-fg=*.mp4")):
            if "_tuple" in p.name:
                continue
            c = p.name.split("-fg=")[0]
            dst = d / f"{c}__s{s}.npz"
            if dst.exists():
                continue
            v = read(p)                                     # VOID's native clock: 12 fps
            idx = np.minimum(np.arange(96) // 2, len(v) - 1)
            g = np.stack([np.asarray(Image.fromarray(fit(v[k])).resize((640, 360), Image.BILINEAR)) for k in idx])
            np.savez_compressed(d / f"{c}__s{s}.npz", gen=g, native_frames=len(v))
            print("collect", c, s, v.shape, flush=True)


if __name__ == "__main__":
    f = {"data": data, "vlm": vlm, "qedit": qedit, "inputs": inputs, "collect": collect}
    if sys.argv[1] == "void":
        void(int(sys.argv[2]))
    else:
        f[sys.argv[1]]()
