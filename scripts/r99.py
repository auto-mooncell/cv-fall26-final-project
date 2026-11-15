"""Round 99 (pre-registered in RESEARCH.md): OpenVE-Bench, 7 of its 8 categories (camera_edit is out of the harness's scope: it needs
new viewpoints), 10 videos each (rng 99), the CURRENT routes vs Kiwi-Edit. Run with R52_RUN=runs/r99 (r52_common).
  select  (cosmos25)   -> items.json, src/<vid>.npy (81 frames, 960x544)
  qedit   (artref312)  Qwen-Image edits frame E (add: 11, else 0) with the instruction -> qedit/<vid>.png, <vid>_mask.png
  vlm     (cosmos25)   Qwen3-VL-32B: boxes (add: the added object on the edit; remove: the removed object, frame 11;
                       change / creative: the object the instruction changes, frame 0; background: the foreground subject
                       to keep, frame 0) + a static caption of the edited frame (round-84 wording) -> vlm.json
  track   (void env)   SAM 2.1 from the box -> tracks/<vid>.npz (81 x 640x360 packed)
  copy    (cosmos25)   add: the frame-11 edit warp-pasted into every frame (round 58f, no generator) -> ours/<vid>.npz
  remove  (cosmos25)   remove: MiniMax-Remover on the SAM 2 track (round 52b) -> ours/<vid>.npz;
                       subtitle: MiniMax on the static edit band, then the edit's new text pixels pasted -> ours/<vid>.npz
  inputs  (cosmos25)   change / creative / background / style: H3 inputs (none = edited frame 0 then the source; src = the
                       source; zone = object track | not-subject | whole frame; static caption) -> inputs_R/<vid>, zones/
  collect (cosmos25)   h3_R85 / h3_R100 -> R85/<vid>.npz, R100/<vid>.npz (81 frames)"""
import csv
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402

CATS = ("local_add", "local_remove", "local_change", "background_change", "global_style", "subtitle_edit", "creative_edit")
REGION = ("local_change", "creative_edit", "background_change", "global_style")
IDX = np.round(np.arange(96) * 80 / 95).astype(int)
KEEP = " Keep everything else in the image exactly unchanged."


def edit_frame(cat):
    return 11 if cat == "local_add" else 0


def select():
    import av
    rows = list(csv.DictReader(open(C.BENCH / "benchmark_videos.csv")))
    rng = random.Random(99)
    out = {}
    (C.O / "src").mkdir(parents=True, exist_ok=True)
    for cat in CATS:
        pool = [r for r in rows if r["edited_type"] == cat]
        for r in sorted(rng.sample(pool, 10), key=lambda r: r["original_video"]):
            vid = Path(r["original_video"]).stem[:4] + "_" + cat
            with av.open(str(C.BENCH / r["original_video"].replace("OpenVE-Bench/", ""))) as c:
                fps = float(c.streams.video[0].average_rate)
                fr = [f.to_image() for _, f in zip(range(C.NF), c.decode(video=0))]
            fr += [fr[-1]] * (C.NF - len(fr))
            w, h = fr[0].size
            cw = min(w, h * C.W / C.H)
            ch = cw * C.H / C.W
            x0, y0 = (w - cw) / 2, (h - ch) / 2
            v = np.stack([np.asarray(f.convert("RGB").resize((C.W, C.H), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch))) for f in fr])
            np.save(C.O / "src" / f"{vid}.npy", v)
            out[vid] = {"cat": cat, "prompt": r["prompt"], "video": r["original_video"], "fps": fps}
            print(vid, cat, r["prompt"][:90], flush=True)
    json.dump(out, open(C.O / "items.json", "w"), indent=1)


def qmask(a, b):
    import cv2
    m = (np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1) > 18).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] >= 0.15 * big:
                keep[lab == k] = 1
    return cv2.dilate(keep, np.ones((11, 11), np.uint8)) > 0


def qedit():
    import torch
    from diffusers import QwenImage21Pipeline
    import r37_run as R37
    d = C.O / "qedit"
    d.mkdir(parents=True, exist_ok=True)
    pipe = None
    for vid, v in C.items().items():
        if v["cat"] == "local_remove" or (d / f"{vid}.png").exists():
            continue
        if pipe is None:
            pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
            pipe.set_progress_bar_config(disable=True)
        s = C.src(vid)[edit_frame(v["cat"])]
        ins = v["prompt"].replace("Overlay an animated", "Add a").replace("Add an animated", "Add a")
        if v["cat"] in ("local_add", "local_change", "subtitle_edit", "creative_edit"):
            ins += KEEP
        elif v["cat"] == "background_change":
            ins += " Keep the people and the foreground objects exactly unchanged."
        big = Image.fromarray(s).resize((1280, 720), Image.LANCZOS)
        out = pipe(prompt=ins, image=big, num_inference_steps=40, generator=torch.Generator("cuda").manual_seed(42)).images[0]
        ed = np.asarray(out.convert("RGB").resize((C.W, C.H), Image.LANCZOS))
        Image.fromarray(ed).save(d / f"{vid}.png")
        Image.fromarray((qmask(ed, s) * 255).astype(np.uint8)).save(d / f"{vid}_mask.png")
        print(vid, "edited", flush=True)


BOXQ = {
    "local_add": ('This image was edited with the instruction: "{ins}"\nOutput only the bounding box of the object that the '
                  'edit ADDED, as JSON: {{"bbox_2d": [x1, y1, x2, y2]}} (0-1000 coordinates).', "edit"),
    "local_remove": ('Frame 11 of a video is shown. Instruction: "{ins}"\nThe instruction asks to remove one object. Output only '
                     'the bounding box of that object in this image as JSON: {{"bbox_2d": [x1, y1, x2, y2]}} (0-1000 coordinates).', 11),
    "local_change": ('The first frame of a video is shown. Instruction: "{ins}"\nOutput only the bounding box of the object or '
                     'person (or the part of it) that the instruction changes, as JSON: {{"bbox_2d": [x1, y1, x2, y2]}} '
                     '(0-1000 coordinates).', 0),
    "creative_edit": ('The first frame of a video is shown. Instruction: "{ins}"\nOutput only the bounding box of the object or '
                      'person that the instruction transforms, as JSON: {{"bbox_2d": [x1, y1, x2, y2]}} (0-1000 coordinates).', 0),
    "background_change": ('The first frame of a video is shown. Instruction: "{ins}"\nThe background will be replaced. Output '
                          'only the bounding box of the main foreground subject (the person or objects in front of the '
                          'background that must be kept), as JSON: {{"bbox_2d": [x1, y1, x2, y2]}} (0-1000 coordinates).', 0),
}
CAPQ = ("This is one frame of a video. Describe the scene for a video generator in 3 to 4 sentences: the setting and "
        "surface, then every visible object with its colour, size and position in the frame. Describe only what is "
        "visible in this frame. Do not describe any motion, events or what happens next.")


def box(t):
    m = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", t)
    if not m:
        return None
    x1, y1, x2, y2 = (float(a) for a in m.groups())
    return [round(x1 * C.W / 1000), round(y1 * C.H / 1000), round(x2 * C.W / 1000), round(y2 * C.H / 1000)]


def vlm():
    import r31_predict as P
    p = C.O / "vlm.json"
    out = json.load(open(p)) if p.exists() else {}
    model = None
    for vid, v in C.items().items():
        if vid in out:
            continue
        if model is None:
            model = P.VLM("qwen3vl")
        e = {}
        ed = C.O / "qedit" / f"{vid}.png"
        if v["cat"] in BOXQ:
            q, where = BOXQ[v["cat"]]
            img = Image.open(ed).convert("RGB") if where == "edit" else Image.fromarray(C.src(vid)[where])
            t = model.ask([img], q.format(ins=v["prompt"]), max_new=80)
            e["bbox_raw"], e["bbox"], e["box_frame"] = t, box(t), (11 if where == "edit" else where)
        if ed.exists():
            e["caption"] = model.ask([Image.open(ed).convert("RGB")], CAPQ, max_new=300)
        out[vid] = e
        json.dump(out, open(p, "w"), indent=1)
        print(vid, e.get("bbox"), "|", e.get("caption", "")[:120], flush=True)


def track():
    import r51_track as T
    vl = json.load(open(C.O / "vlm.json"))
    d = C.O / "tracks"
    d.mkdir(parents=True, exist_ok=True)
    pred = None
    for vid, v in C.items().items():
        dst = d / f"{vid}.npz"
        b = vl.get(vid, {}).get("bbox")
        if dst.exists() or b is None:
            continue
        if pred is None:
            from sam2.build_sam import build_sam2_video_predictor
            pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", str(C.R / "weights/sam2.1/sam2.1_hiera_large.pt"), device="cuda")
        f0 = vl[vid]["box_frame"]
        vid_np = np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in C.src(vid)])
        res = T.run(pred, vid_np, {"region": {"box": b, "frame": f0}})["region"]
        if v["cat"] != "local_add":
            mask = res["mask"]
        else:  # round 52: the added object's box moved with what lies under it
            uv = res["uv"]
            ok = np.isfinite(uv[:, 0])
            ref = uv[11] if ok[11] else (uv[ok][0] if ok.any() else np.zeros(2))
            x0, y0, x1, y1 = [q * s for q, s in zip(b, (640 / 960, 360 / 544, 640 / 960, 360 / 544))]
            mask = np.zeros((C.NF, 640 * 360 // 8), np.uint8)
            last = np.zeros(2)
            for k in range(C.NF):
                sh = (uv[k] - ref) if ok[k] else last
                last = sh
                m = np.zeros((360, 640), bool)
                a0, b0, a1, b1 = int(max(0, x0 + sh[0])), int(max(0, y0 + sh[1])), int(min(640, x1 + sh[0])), int(min(360, y1 + sh[1]))
                if a1 > a0 and b1 > b0:
                    m[b0:b1, a0:a1] = True
                mask[k] = np.packbits(m.reshape(-1))
        np.savez_compressed(dst, mask=mask, box=np.array(b))
        print(vid, v["cat"], b, flush=True)


def copy():
    import cv2
    import r50_stab as R50
    import r58f_prep as F
    (C.O / "ours").mkdir(exist_ok=True)
    for vid, v in C.items().items():
        dst = C.O / "ours" / f"{vid}.npz"
        if v["cat"] != "local_add" or dst.exists():
            continue
        s = C.src(vid)
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        mk = (np.asarray(Image.open(C.O / "qedit" / f"{vid}_mask.png").convert("L")) > 127).astype(np.float32)
        cp = R50.warp_paste(s, ed, cv2.GaussianBlur(mk, (0, 0), 2.0)[..., None], F.homs(vid, s))
        C.save(dst, cp)
        print(vid, "copy", int(mk.sum()), flush=True)


def remove():
    import time
    import cv2
    import torch
    import r51_common as C51
    repo, wts = C.R / "third_party/MiniMax-Remover", C.R / "weights/minimax-remover"
    sys.path.insert(0, str(repo))
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    W, H = 832, 480
    todo = [k for k, v in C.items().items() if v["cat"] in ("local_remove", "subtitle_edit") and not (C.O / "ours" / f"{k}.npz").exists()]
    if not todo:
        return
    pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(wts / "transformer"), torch_dtype=torch.float16),
                                    vae=AutoencoderKLWan.from_pretrained(str(wts / "vae"), torch_dtype=torch.float16),
                                    scheduler=UniPCMultistepScheduler.from_pretrained(str(wts / "scheduler"))).to("cuda")
    (C.O / "ours").mkdir(exist_ok=True)
    its = C.items()
    for vid in todo:
        dst = C.O / "ours" / f"{vid}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        src = C.src(vid)
        if its[vid]["cat"] == "local_remove":
            tp = C.O / "tracks" / f"{vid}.npz"
            if not tp.exists():
                continue
            m = C51.unpack(np.load(tp)["mask"])
        else:  # subtitle: the band the edit changed (subtitles sit at a fixed screen position), every frame
            band = np.asarray(Image.open(C.O / "qedit" / f"{vid}_mask.png").convert("L")) > 127
            band = cv2.dilate(band.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            m = np.repeat(np.asarray(Image.fromarray(band.astype(np.uint8) * 255).resize((640, 360), Image.NEAREST))[None] > 127, C.NF, 0)
        img = torch.from_numpy(np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.BICUBIC)) for f in src])).float() / 127.5 - 1.0
        msk = torch.from_numpy(np.stack([np.asarray(Image.fromarray(f.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
                                         for f in m])[..., None].astype(np.float32))
        out = pipe(images=img, masks=msk, num_frames=C.NF, height=H, width=W, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        v = (np.asarray(out) * 255).round().clip(0, 255).astype(np.uint8)
        v = np.stack([np.asarray(Image.fromarray(f).resize((C.W, C.H), Image.BICUBIC)) for f in v])
        if its[vid]["cat"] == "subtitle_edit" and "replace" in its[vid]["prompt"].lower():
            # new text: the edit's pixels that differ from the text-free frame inside the band, pasted at every frame
            ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB")).astype(np.int16)
            band = np.asarray(Image.open(C.O / "qedit" / f"{vid}_mask.png").convert("L")) > 127
            txt = (np.abs(ed - v[0].astype(np.int16)).max(-1) > 40) & band
            v[:, txt] = ed[txt].astype(np.uint8)
        C.save(dst, v)
        print(vid, its[vid]["cat"], f"{time.time() - t0:.0f} s", flush=True)


def inputs():
    import cv2
    import r30_inputs as R30
    import r51_common as C51
    vl = json.load(open(C.O / "vlm.json"))
    (C.O / "zones").mkdir(exist_ok=True)
    for vid, v in C.items().items():
        if v["cat"] not in REGION:
            continue
        d = C.O / "inputs_R" / vid
        if (d / "meta.json").exists():
            continue
        s = C.src(vid)
        ed = np.asarray(Image.open(C.O / "qedit" / f"{vid}.png").convert("RGB"))
        if v["cat"] == "global_style":
            z = np.ones((96, 360, 640), bool)
        else:
            tp = C.O / "tracks" / f"{vid}.npz"
            if not tp.exists():
                print("skip (no track)", vid, flush=True)
                continue
            m = C51.unpack(np.load(tp)["mask"]).astype(np.uint8)[IDX]
            k = np.ones((19, 19), np.uint8)
            m = np.stack([cv2.dilate(f, k) > 0 for f in m])
            z = ~m if v["cat"] == "background_change" else m
        z[0] = False
        np.savez_compressed(C.O / "zones" / f"{vid}.npz", zone=np.packbits(z.reshape(-1)))
        none = s.copy()
        none[0] = ed
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", none[IDX])
        R30.write(d / "src.mp4", s[IDX])
        (d / "prompt.txt").write_text(vl[vid].get("caption", v["prompt"]).strip() + "\n")
        json.dump({"pair": vid, "t_e": 0, "frames": 96, "arm": "r99 region route", "kind": v["cat"]}, open(d / "meta.json", "w"))
        print(vid, v["cat"], "zone frac %.3f" % z[1:].mean(), flush=True)


def collect():
    for arm in ("R85", "R100"):
        (C.O / arm).mkdir(exist_ok=True)
        for p in sorted((C.O / f"h3_{arm}").glob("*__f1_s42.npz")):
            vid = p.name.split("__")[0]
            dst = C.O / arm / f"{vid}.npz"
            if not dst.exists():
                C.save(dst, np.load(p)["gen"])
    print("collected", flush=True)


if __name__ == "__main__":
    {"select": select, "qedit": qedit, "vlm": vlm, "track": track, "copy": copy, "remove": remove, "inputs": inputs,
     "collect": collect}[sys.argv[1]]()
