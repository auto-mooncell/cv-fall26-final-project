"""Round 28 (2026-11-05, user "继续吧" = yes to "test making a resting object move on more scenes").
Arm A (control): H3 f3 continuation of the UNEDITED real clip, from a frame t where the cause (a rolling ball, a turning
  stick, a release) is already under way inside the pinned prefix and the real video later shows a resting object set in
  motion or a fall. none.mp4 = src.mp4; neutral prompt naming the objects only.
Arm B: five round-26 table clips (ramp left out: naming the ramp steers the ball), a light paper cup vs the round-26 M box
  at the same place, both pasted in EVERY frame (round-26 rule).
Arm C: the round-27 re-timed drops (basket_del_t2, duck_box_water_t2) with "hangs above" -> "is above" in the prompt
  (only change); "hangs" may itself have asked for hanging.
Steps:  scan    (venv sgr_vdn_h3) -> runs/r28/scan/<cid>.jpg (frames every 6 + motion energy, to pick t)
        a       (venv sgr_vdn_h3) -> runs/r28/inputs/A_<name>/  + C_<id>/ ; runs/r28/check_A.jpg
        bedit   (venv artref312)  -> runs/r28/edits/cup_<clip>.png (Qwen, red rectangle = round-26 M region)
        b       (venv sgr_vdn_h3) -> runs/r28/inputs/B_{cup,box}_<clip>/ ; runs/r28/check_B.jpg
        H3 f3: scripts/r25_h3real19.py --inp runs/r28/inputs --out runs/r28/h3 --arms f3 --seed {42,2}"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
RAW = R / "data/real_eval/raw"
O = R / "runs/r28"
T_E, N = 8, 96
SCAN = ["physics_iq/0008", "physics_iq/0007", "physics_iq/0029", "physics_iq/0030", "physics_iq/0031", "physics_iq/0032",
        "physics_iq/0033", "physics_iq/0035", "physics_iq/0050", "physics_iq/0151", "piq2/0002", "piq2/0014", "piq2/0053",
        "piq2/0056", "piq2/0059", "piq2/0095", "piq2/0104", "piq2/0107", "piq2/0161", "piq2/0170", "piq2/0173", "piq2/0182"]
SOFA = "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa."
WALL = "A fixed camera films a wooden table against a white wall."
# name, clip key, t (30 fps source frame; the pinned prefix covers source frames t-10 .. t+4), prompt, what the real video shows
ARM_A = [
    ("duck_hit", "physics_iq/0008", 92, SOFA + " A yellow rubber duck stands on the table. A dark ball rolls on the table.",
     "the ball hits the duck; the duck is pushed a little and the ball bounces back"),
    ("ball_train", "physics_iq/0029", 88, SOFA + " A dark ball and an orange ball lie on the table. A grey ball rolls on the table.",
     "the grey ball hits the dark ball; the orange ball shoots off to the right"),
    ("stick_dominos", "physics_iq/0035", 86, WALL + " A row of standing dominoes in yellow, red, pink, green, blue and purple and a black turntable with a wooden stick are on the table.",
     "the stick pushes the purple domino; the whole row topples"),
    ("duck_dominos", "piq2/0056", 80, WALL + " A row of black and white dominoes stands on the table with a yellow rubber duck in the row, and a black turntable with a wooden stick is on the right.",
     "the stick topples the right dominoes; they stop at the duck"),
    ("cradle", "piq2/0161", 88, WALL + " A Newton's cradle with five steel balls stands on the table, and a blue object is on the left.",
     "the released ball strikes the row; the ball at the far end swings out"),
    ("stack_release", "piq2/0182", 90, "A fixed camera films a wooden table against a light blue wall. A red block stands on the table with a yellow block across its top and a blue block standing on the yellow block; an orange gripper is above them.",
     "the stack topples; the blocks fall onto the table"),
    ("ball_block_fall", "piq2/0002", 88, "A fixed camera films a white cushion against a grey wall. A brown ball and a red block are above the cushion.",
     "the ball and the block drop onto the cushion"),
    ("basket_fall", "piq2/0014", 84, WALL + " A black plastic crate stands on the table, and an orange basketball is above it.",
     "the ball drops into the crate"),
    ("duck_box_fall", "piq2/0059", 87, WALL + " A dark green box stands on the table, and a small yellow rubber duck is above it.",
     "the duck drops into the box"),
]
ARM_C = {"basket_del_t2": "An orange basketball hangs above the table.", "duck_box_water_t2": "A small yellow rubber duck hangs above it."}
B_CLIPS = ["duck", "nothing", "train", "front", "glass"]
SCENE2 = {  # = scripts/r26_inputs.py
    "duck": "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa. A yellow rubber duck stands on the right side of the table. A dark ball rolls on the table.",
    "nothing": "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa. Two small balls rest near the back edge. An orange ball rolls on the table.",
    "train": "A fixed camera films a light wooden coffee table indoors. A grey ball, a dark ball and an orange ball are on the table, and the balls are moving.",
    "front": "A fixed camera films a light wooden table indoors with a white box standing at the back. A dark ball rolls on the table.",
    "glass": "A fixed camera films a wooden table indoors against a white wall. A sheet of glass lies on the right part of the table and sticks out beyond its edge. A blue ball rolls on the table.",
}
OBJ = {"box": "A brown cardboard box stands on the table; it is a real, rigid object.",
       "cup": "An empty white paper cup stands on the table; it is a real, light object."}
CUP_EDIT = ("Add an empty white paper cup standing upright on the table inside the red rectangle, filling the rectangle, with a "
            "soft contact shadow and lighting matching the scene. Remove the red rectangle. Change nothing else.")


def clip_path(key):
    d, cid = key.split("/")
    return next((RAW / d).glob(cid + "_*.mp4"))


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def write(p, v, fps=24):
    import av
    with av.open(str(p), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = v.shape[2], v.shape[1], "yuv420p"
        st.options = {"crf": "10"}
        for f in v:
            for pk in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def sheet(rows, names, path):
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.concatenate(rows, 0))
    dr = ImageDraw.Draw(im)
    for i, n in enumerate(names):
        dr.rectangle([0, i * 216, 8 * len(n) + 8, i * 216 + 14], fill=(0, 0, 0))
        dr.text((4, i * 216 + 2), n, fill=(255, 255, 0))
    im.save(path, quality=85)


def scan():
    import av
    from PIL import Image, ImageDraw
    (O / "scan").mkdir(parents=True, exist_ok=True)
    for key in SCAN:
        p = clip_path(key)
        with av.open(str(p)) as c:
            fr = np.stack([x.to_ndarray(format="rgb24", width=320, height=180) for x in c.decode(video=0)])
        n = len(fr)
        e = np.r_[0, (np.abs(np.diff(fr.astype(np.int16), axis=0)).max(-1) > 25).mean((1, 2)) * 1000]
        ks = list(range(0, n, 6))
        cols = 10
        rows = (len(ks) + cols - 1) // cols
        im = Image.new("RGB", (320 * cols, 180 * rows))
        dr = ImageDraw.Draw(im)
        for i, k in enumerate(ks):
            x, y = (i % cols) * 320, (i // cols) * 180
            im.paste(Image.fromarray(fr[k]), (x, y))
            dr.rectangle([x, y, x + 120, y + 14], fill=(0, 0, 0))
            dr.text((x + 3, y + 2), f"f{k} m{e[max(0, k - 2):k + 3].mean():.0f}", fill=(255, 255, 0))
        im.save(O / "scan" / f"{key.split('/')[1]}.jpg", quality=80)
        print(key, p.name.split("trimmed-")[1], "frames", n, flush=True)


def arm_a():
    import av
    from PIL import Image
    rows, names = [], []
    for name, key, t, prompt, real in ARM_A:
        d = O / "inputs" / f"A_{name}"
        d.mkdir(parents=True, exist_ok=True)
        with av.open(str(clip_path(key))) as c:
            fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in c.decode(video=0)]
        idx = np.clip(np.round(t - T_E * 30 / 24 + np.arange(N) * 30 / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx])
        write(d / "src.mp4", v)
        if not (d / "none.mp4").exists():
            os.symlink(d / "src.mp4", d / "none.mp4")
        (d / "prompt.txt").write_text(prompt)
        json.dump({"pair": f"A_{name}", "t_e": T_E, "frames": N, "clip": clip_path(key).name, "t_src30": t, "real": real,
                   "arm": "A unedited"}, open(d / "meta.json", "w"))
        rows.append(np.concatenate([np.asarray(Image.fromarray(v[k]).resize((384, 216))) for k in (0, 6, 11, 16, 24, 40)], 1))
        names.append(f"A_{name} t{t}  input frames 0 6 11(last pinned) | real 16 24 40")
        print("A", name, "src frames", idx[0], idx[11], idx[-1], flush=True)
    for iid, old in ARM_C.items():
        s, d = R / "runs/r27/inputs" / iid, O / "inputs" / f"C_{iid}"
        d.mkdir(parents=True, exist_ok=True)
        for f in ("src.mp4", "none.mp4"):
            if not (d / f).exists():
                os.symlink(s / f, d / f)
        p = (s / "prompt.txt").read_text()
        assert old in p
        (d / "prompt.txt").write_text(p.replace("hangs above", "is above"))
        m = json.load(open(s / "meta.json"))
        m.update(pair=f"C_{iid}", arm="C wording")
        json.dump(m, open(d / "meta.json", "w"))
        print("C", iid, (d / "prompt.txt").read_text(), flush=True)
    sheet(rows, names, O / "check_A.jpg")


def arm_d():
    """v2 (2026-11-05 ~09:00, after reading arm A): in A, H3 repeatedly sent the scene back to the state of the window's first
    frames (objects rise back into the gripper, dominoes stand up again, the moving ball rolls back to its start). One change:
    a short prefix. t_e = 4 -> the runner pins latent groups [0], [1-4] = 5 frames; the window starts 1.25 source frames
    before t, so the pinned frames end where A's did (source ~t+4) but no longer show the earlier state."""
    import av
    from PIL import Image
    rows, names = [], []
    for name, key, t, prompt, real in ARM_A:
        d = O / "inputs_d" / f"D_{name}"  # own dir: workers of A/B/C list runs/r28/inputs at each start
        d.mkdir(parents=True, exist_ok=True)
        with av.open(str(clip_path(key))) as c:
            fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in c.decode(video=0)]
        idx = np.clip(np.round(t - 1.25 + np.arange(N) * 30 / 24).astype(int), 0, len(fr) - 1)
        v = np.stack([fr[i] for i in idx])
        write(d / "src.mp4", v)
        if not (d / "none.mp4").exists():
            os.symlink(d / "src.mp4", d / "none.mp4")
        (d / "prompt.txt").write_text(prompt)
        json.dump({"pair": f"D_{name}", "t_e": 4, "frames": N, "clip": clip_path(key).name, "t_src30": t, "real": real,
                   "arm": "D unedited, short prefix (5 pinned frames)"}, open(d / "meta.json", "w"))
        rows.append(np.concatenate([np.asarray(Image.fromarray(v[k]).resize((384, 216))) for k in (0, 2, 4, 8, 16, 32)], 1))
        names.append(f"D_{name}  input frames 0 2 4(last pinned) | real 8 16 32")
        print("D", name, "src frames", idx[0], idx[4], idx[-1], flush=True)
    sheet(rows, names, O / "check_D.jpg")


def bedit(seed=42):
    import torch
    from diffusers import QwenImage21Pipeline
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(R / "scripts"))
    import r24_edit as E
    items = {i["id"]: i for i in json.load(open(R / "runs/r26/items.json"))["items"]}
    (O / "edits").mkdir(parents=True, exist_ok=True)
    todo = [n for n in B_CLIPS if not (O / "edits" / f"cup_{n}.png").exists()]
    if not todo:
        return
    pipe = QwenImage21Pipeline.from_pretrained(E.QI, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for n in todo:
        it = items[f"{n}_M"]
        v = E.src24(it["clip"])
        fr = Image.fromarray(v[int(round(it["t_e"] * 24 / 30))])
        ann = fr.copy()
        ImageDraw.Draw(ann).rectangle(it["region"], outline=(255, 0, 0), width=4)
        out = pipe(prompt=CUP_EDIT, image=ann, num_inference_steps=40, generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.save(O / "edits" / f"cup_{n}_raw.png")
        out = np.asarray(out.convert("RGB").resize((1280, 720), Image.LANCZOS), dtype=np.float32)
        m = E.paste_mask(it["region"], scale=1.5)
        res = (m * out + (1 - m) * np.asarray(fr, dtype=np.float32)).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(res).save(O / "edits" / f"cup_{n}.png")
        print("cup edit", n, flush=True)


def arm_b():
    """as scripts/r26_inputs.py (same alignment mode, read from the round-26 M meta), but the delta goes into ALL frames"""
    from PIL import Image
    sys.path.insert(0, str(R / "scripts"))
    import r26_inputs as RI
    items = {i["id"]: i for i in json.load(open(R / "runs/r26/items.json"))["items"]}
    rows, names = [], []
    for n in B_CLIPS:
        it = items[f"{n}_M"]
        base = R / "runs/r25/inputs" / f"{it['clip']}__0"
        src = read(base / "src.mp4")
        T, H, W = src.shape[:3]
        mode = json.load(open(R / "runs/r26/inputs" / f"{n}_M" / "meta.json"))["align"][0]
        s24 = np.load(R / "runs/r24/src24" / f"{it['clip']}.npy", mmap_mode="r")
        f0 = np.asarray(s24[int(round(it["t_e"] * 24 / 30))])
        for obj, ep in (("box", R / "runs/r26/edits" / f"{n}_M.png"), ("cup", O / "edits" / f"cup_{n}.png")):
            ed = np.asarray(Image.open(ep).convert("RGB"))
            delta = RI.geom(ed, W, H, mode).astype(np.float32) - RI.geom(f0, W, H, mode).astype(np.float32)
            none = (src.astype(np.float32) + delta).round().clip(0, 255).astype(np.uint8)
            d = O / "inputs" / f"B_{obj}_{n}"
            d.mkdir(parents=True, exist_ok=True)
            write(d / "none.mp4", none)
            if not (d / "src.mp4").exists():
                os.symlink(base / "src.mp4", d / "src.mp4")
            (d / "prompt.txt").write_text(SCENE2[n] + " " + OBJ[obj])
            json.dump({"pair": f"B_{obj}_{n}", "t_e": T_E, "frames": T, "clip": it["clip"], "arm": f"B {obj} every frame",
                       "region": it["region"], "align": mode}, open(d / "meta.json", "w"))
            rows.append(np.concatenate([np.asarray(Image.fromarray(none[k]).resize((384, 216))) for k in (0, 8, 11, 20, 40, 60)], 1))
            names.append(f"B_{obj}_{n}  input frames 0 8 11 | 20 40 60 (H3 regenerates these)")
            print("B", obj, n, "mode", mode, flush=True)
    sheet(rows, names, O / "check_B.jpg")


if __name__ == "__main__":
    {"scan": scan, "a": arm_a, "d": arm_d,"bedit": bedit, "b": arm_b}[sys.argv[1]]()
