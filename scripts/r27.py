"""Round 27 (2026-11-05, ): varied edits on varied real scenes with the pipeline that
worked (Qwen-Image-2.1 edits frame t; H3 33B continues with the f3 feeding and a neutral prompt), using the round-26 rules:
static edits apply to EVERY frame (the scene was always like this: no object popping in or vanishing mid-video), and the
prompt names the scene's objects without any route or outcome. Scenes: Physics-IQ (CC BY 4.0, static camera, 4K 30 fps).
Steps:  decode (venv sgr_vdn_h3: av)   -> runs/r27/src/<id>.npy  (96 x 720 x 1280 x 3, 24 fps window, t_e = 8) + <id>_t.png
        edit   (venv artref312: Qwen)  -> runs/r27/edits/<id>.png  (prompt only, no rectangle)
        inputs (venv sgr_vdn_h3)       -> runs/r27/inputs/<id>/{src,none}.mp4, meta.json, prompt.txt, mask.png
        H3 f3 continuation: scripts/r25_h3real19.py --inp runs/r27/inputs --out runs/r27/h3 --arms f3 --seed {42,2}"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
RAW = R / "data/real_eval/raw"
O = R / "runs/r27"
T_E, N = 8, 96
D = ("A fixed camera films a light wooden coffee table indoors in front of a yellow sofa.")
ITEMS = [  # id, raw clip, t (source frame, 30 fps), edit prompt for Qwen, H3 prompt (neutral), expected outcome
    ("dominos_duck_del", "piq2/0056_full-videos_30FPS_perspective-center_take-1_trimmed-duck-and-dominos.mp4", 80,
     "Remove the yellow rubber duck completely and fill the area with the wooden table and the background, so it looks as if the duck was never there. Keep every domino exactly as it is. Change nothing else.",
     "A fixed camera films a wooden table indoors. A row of black and white dominoes stands on the table, and a black turntable with a wooden stick is on the right.",
     "the chain does not stop where the duck was: the falling dominoes reach and topple the left group"),
    ("dominos_gap_add", "physics_iq/0050_full-videos_30FPS_perspective-center_take-1_trimmed-dominos-with-space.mp4", 75,
     "Add one more black domino standing upright on the table in the empty gap between the two groups of dominoes, the same size and spacing as the others, with a soft contact shadow. Change nothing else.",
     "A fixed camera films a wooden table indoors. A row of black and white dominoes stands on the table, and a black turntable with a wooden stick is on the right. One black domino stands between the two groups; it is a real, rigid object.",
     "the chain crosses the gap through the new domino and topples the left group"),
    ("basket_del", "piq2/0014_full-videos_30FPS_perspective-center_take-1_trimmed-ball-in-basket.mp4", 75,
     "Remove the black plastic crate completely and fill the area with the wooden table and the white wall, so it looks as if the crate was never there. Keep the orange basketball exactly as it is. Change nothing else.",
     "A fixed camera films a wooden table against a white wall. An orange basketball hangs above the table.",
     "the ball falls onto the bare table, bounces and rolls"),
    ("duck_box_water", "piq2/0059_full-videos_30FPS_perspective-center_take-1_trimmed-duck-falls-in-box.mp4", 75,
     "Replace the dark green box with a clear glass bowl filled with water, standing on the table at the same place and of similar size, with realistic reflections and refraction. Change nothing else.",
     "A fixed camera films a wooden table against a white wall. A clear glass bowl full of water stands on the table. A small yellow rubber duck hangs above it.",
     "the duck drops into the water with a splash and floats"),
    ("kettle_del", "piq2/0197_full-videos_30FPS_perspective-center_take-1_trimmed-weight-protects-duck.mp4", 76,
     "Remove the black kettlebell completely and fill the area with the wooden table and the sofa behind it, so it looks as if the kettlebell was never there. Keep the yellow rubber duck exactly as it is. Change nothing else.",
     D + " A yellow rubber duck stands on the table. A grey ball rolls on the table.",
     "the ball reaches the duck and knocks it or pushes it"),
    ("kettle_cup", "piq2/0197_full-videos_30FPS_perspective-center_take-1_trimmed-weight-protects-duck.mp4", 76,
     "Replace the black kettlebell with an empty white paper cup standing upright on the table at the same place, of similar height, with a soft contact shadow. Keep the yellow rubber duck exactly as it is. Change nothing else.",
     D + " A yellow rubber duck and an empty white paper cup stand on the table; the cup is a real, light object. A grey ball rolls on the table.",
     "the ball knocks the light cup over or away (unlike the kettlebell, which stops the ball)"),
    ("rolloff_book", "physics_iq/0022_full-videos_30FPS_perspective-left_take-1_trimmed-ball-rolls-off.mp4", 76,
     "Add a thick closed hardcover book lying flat on the table near its right edge, in the middle of the table's depth, with a soft contact shadow and lighting matching the scene. Change nothing else.",
     D + " A thick hardcover book lies on the table; it is a real, rigid object. A grey ball rolls on the table.",
     "the ball hits the book and bounces back instead of rolling off the table"),
    ("behind_glass", "physics_iq/0146_full-videos_30FPS_perspective-center_take-1_trimmed-roll-behind-box.mp4", 74,
     "Replace the white box with a clear transparent glass box of the same shape and size at the same place, so the table and the sofa are visible through it, with realistic reflections. Change nothing else.",
     "A fixed camera films a light wooden table indoors. A clear glass box stands on the table. A grey ball rolls on the table.",
     "the ball stays visible through the glass while it passes behind the box"),
]


def decode():
    import av
    from PIL import Image
    (O / "src").mkdir(parents=True, exist_ok=True)
    for iid, clip, t, *_ in ITEMS:
        if (O / "src" / f"{iid}.npy").exists():
            continue
        with av.open(str(RAW / clip)) as c:
            fr = [x.to_ndarray(format="rgb24", width=1280, height=720) for x in c.decode(video=0)]
        s = t - T_E * 30 / 24
        idx = np.clip(np.round(s + np.arange(N) * 30 / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx])
        np.save(O / "src" / f"{iid}.npy", v)
        Image.fromarray(v[T_E]).save(O / "src" / f"{iid}_t.png")
        print(iid, "window src frames", idx[0], idx[-1], "t", idx[T_E], flush=True)


def edit(seed=42):
    import torch
    from diffusers import QwenImage21Pipeline
    from PIL import Image
    (O / "edits").mkdir(parents=True, exist_ok=True)
    todo = [it for it in ITEMS if not (O / "edits" / f"{it[0]}.png").exists()]
    if not todo:
        return
    pipe = QwenImage21Pipeline.from_pretrained("/path/to/artref/models/Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for iid, clip, t, ep, *_ in todo:
        fr = Image.open(O / "src" / f"{iid}_t.png").convert("RGB")
        out = pipe(prompt=ep, image=fr, num_inference_steps=40, generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.convert("RGB").resize((1280, 720), Image.LANCZOS).save(O / "edits" / f"{iid}.png")
        print("edit", iid, flush=True)


def inputs():
    """the static change = where the Qwen output differs from frame t (cleaned, dilated, feathered); pasted into every
    frame of the window. Also writes a check sheet runs/r27/inputs_check.jpg (frame t, edit, mask, input frames 0 / 11)."""
    import av
    from PIL import Image, ImageDraw, ImageFilter

    def write(p, v, fps=24):
        with av.open(str(p), "w") as c:
            st = c.add_stream("libx264", rate=fps)
            st.width, st.height, st.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
            st.options = {"crf": "10"}
            for f in v:
                for pk in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                    c.mux(pk)
            for pk in st.encode():
                c.mux(pk)
    rows = []
    for iid, clip, t, ep, hp, exp in ITEMS:
        d = O / "inputs" / iid
        v = np.load(O / "src" / f"{iid}.npy")
        ed = np.asarray(Image.open(O / "edits" / f"{iid}.png").convert("RGB")).astype(np.float32)
        f0 = v[T_E].astype(np.float32)
        diff = np.abs(ed - f0).max(-1)
        m = Image.fromarray(((diff > 28) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(31))
        mb = np.asarray(m) > 127
        # keep only large blobs: drop the rest by a coarse block test
        blk = mb.reshape(45, 16, 80, 16).mean((1, 3)) > 0.3
        mb &= np.kron(blk, np.ones((16, 16), bool))
        mb = np.asarray(Image.fromarray((mb * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(15))) > 127
        # tone match (01:40, after the first check sheet showed a pale "ghost box" on the wall in basket_del; v2 01:45): the
        # low-frequency difference frame t - edit is measured on 16 px blocks OUTSIDE the mask (within 160 px of it), filled
        # smoothly into the masked blocks (harmonic fill on the 45 x 80 grid), upsampled and added inside the mask -> no edges
        near = np.asarray(Image.fromarray((mb * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(161))) > 127
        out_m = (near & ~mb).reshape(45, 16, 80, 16).mean((1, 3))
        dif = ((f0 - ed) * (near & ~mb)[..., None]).reshape(45, 16, 80, 16, 3).sum((1, 3)) / np.maximum(out_m[..., None] * 256, 1)
        known = out_m > 0.5
        F = np.where(known[..., None], dif, 0.0)
        for _ in range(400):
            P = np.pad(F, ((1, 1), (1, 1), (0, 0)), mode="edge")
            avg = (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4
            F = np.where(known[..., None], dif, avg)
        corr = np.stack([np.asarray(Image.fromarray(F[..., k].astype(np.float32)).resize((1280, 720), Image.BICUBIC)) for k in range(3)], -1)
        ed = np.where(mb[..., None], ed + corr, ed).clip(0, 255)
        a = np.asarray(Image.fromarray((mb * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)), np.float32)[..., None] / 255
        out = (a * ed[None] + (1 - a) * v.astype(np.float32)).round().clip(0, 255).astype(np.uint8)
        rs = lambda x: np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BICUBIC)) for f in x])  # noqa: E731
        d.mkdir(parents=True, exist_ok=True)
        write(d / "src.mp4", rs(v))
        write(d / "none.mp4", rs(out))
        json.dump({"pair": iid, "t_e": T_E, "frames": N, "clip": clip, "t_src30": t, "expected": exp,
                   "mask_px": int(mb.sum())}, open(d / "meta.json", "w"))
        (d / "prompt.txt").write_text(hp)
        Image.fromarray((mb * 255).astype(np.uint8)).save(d / "mask.png")
        row = [v[T_E], ed.astype(np.uint8), np.repeat((mb * 255).astype(np.uint8)[..., None], 3, -1), out[0], out[T_E + 3]]
        rows.append(np.concatenate([np.asarray(Image.fromarray(x).resize((384, 216))) for x in row], 1))
        print("inputs", iid, "mask px", int(mb.sum()), flush=True)
    sheet = Image.fromarray(np.concatenate(rows, 0))
    dr = ImageDraw.Draw(sheet)
    for i, it in enumerate(ITEMS):
        dr.text((4, i * 216 + 4), it[0], fill=(255, 255, 0))
    sheet.save(O / "inputs_check.jpg", quality=85)


# v2 (02:20, after the first read): in basket_del, duck_box_water and behind_glass the cause (the release, the ball entering)
# started AFTER t, so H3 had no sign that anything would move (invalid tests, my design error). Re-timed so the motion is
# inside the pinned prefix; the same static edit (edits/<id>.png, made on the old frame t) is pasted, but not over pixels that
# move in the source (|src_k - old frame t| > 30, dilated), so the falling / rolling object stays visible through the edit.
RETIME = {"basket_del": 84, "duck_box_water": 87, "behind_glass": 84}


def retime():
    import av
    from PIL import Image, ImageDraw, ImageFilter
    write = None
    rows = []
    for iid, clip, t0, ep, hp, exp in ITEMS:
        if iid not in RETIME:
            continue
        t = RETIME[iid]
        nid = iid + "_t2"
        with av.open(str(RAW / clip)) as c:
            fr = [x.to_ndarray(format="rgb24", width=1280, height=720) for x in c.decode(video=0)]
        s0 = t - T_E * 30 / 24
        idx = np.clip(np.round(s0 + np.arange(N) * 30 / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx]).astype(np.float32)
        ref = np.load(O / "src" / f"{iid}.npy")[T_E].astype(np.float32)  # the frame the edit was made on (no motion yet)
        d_old = O / "inputs" / iid
        mb = np.asarray(Image.open(d_old / "mask.png")) > 127
        none_old = None
        # the tone-matched edit = old none.mp4 frame t_e upsampled is lossy; rebuild it exactly as inputs() did
        ed = np.asarray(Image.open(O / "edits" / f"{iid}.png").convert("RGB")).astype(np.float32)
        near = np.asarray(Image.fromarray((mb * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(161))) > 127
        out_m = (near & ~mb).reshape(45, 16, 80, 16).mean((1, 3))
        dif = ((ref - ed) * (near & ~mb)[..., None]).reshape(45, 16, 80, 16, 3).sum((1, 3)) / np.maximum(out_m[..., None] * 256, 1)
        known = out_m > 0.5
        F = np.where(known[..., None], dif, 0.0)
        for _ in range(400):
            P = np.pad(F, ((1, 1), (1, 1), (0, 0)), mode="edge")
            F = np.where(known[..., None], dif, (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4)
        corr = np.stack([np.asarray(Image.fromarray(F[..., k].astype(np.float32)).resize((1280, 720), Image.BICUBIC)) for k in range(3)], -1)
        ed = np.where(mb[..., None], ed + corr, ed).clip(0, 255)
        a = np.asarray(Image.fromarray((mb * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)), np.float32) / 255
        out = np.empty_like(v)
        for k in range(N):
            mov = (np.abs(v[k] - ref).max(-1) > 30).astype(np.uint8) * 255
            mov = np.asarray(Image.fromarray(mov).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
            ak = (a * (1 - mov))[..., None]
            out[k] = ak * ed + (1 - ak) * v[k]
        v8, o8 = v.round().astype(np.uint8), out.round().clip(0, 255).astype(np.uint8)
        rs = lambda x: np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BICUBIC)) for f in x])  # noqa: E731
        d = O / "inputs" / nid
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in (("src.mp4", rs(v8)), ("none.mp4", rs(o8))):
            with av.open(str(d / name), "w") as c:
                st = c.add_stream("libx264", rate=24)
                st.width, st.height, st.pix_fmt = 960, 544, "yuv420p"
                st.options = {"crf": "10"}
                for f in arr:
                    for pk in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                        c.mux(pk)
                for pk in st.encode():
                    c.mux(pk)
        json.dump({"pair": nid, "t_e": T_E, "frames": N, "clip": clip, "t_src30": t, "expected": exp, "retimed_from": t0}, open(d / "meta.json", "w"))
        (d / "prompt.txt").write_text(hp)
        rows.append(np.concatenate([np.asarray(Image.fromarray(o8[k]).resize((384, 216))) for k in (0, 4, 8, 10, 11, 20)], 1))
        print("retime", nid, "src frames", idx[0], idx[-1], flush=True)
    Image.fromarray(np.concatenate(rows, 0)).save(O / "retime_check.jpg", quality=85)


if __name__ == "__main__":
    {"decode": decode, "edit": edit, "inputs": inputs, "retime": retime}[sys.argv[1]]()
