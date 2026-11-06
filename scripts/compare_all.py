"""All methods we ran, side by side on the same test (unblinded, labelled). Three sets, because the three test
sets use different insertions:
  real19   19 real clips, data/real_eval interventions (rounds 3-20), 96 frames on the 24 fps timeline
  heldout  held-out real pseudo-pairs, duck_center 0000-0007 (rounds 20-22), 49 frames at 12 fps
  r24      round 24 (Qwen-Image edit of frame t + MiniMax-H3 continuation), 24 fps
Writes runs/compare_all/<set>/<pair>.mp4 and a 6-frame contact sheet <pair>.jpg next to each.
Usage: /share/apps/anaconda3/2025.06/bin/python scripts/compare_all.py [real19|heldout|r24 ...]"""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/path/to/project")
RUNS = ROOT / "runs"
OUT = RUNS / "compare_all"
CJK = "/path/to/fonts/NotoSansCJKsc-Bold.otf"  # Noto Sans CJK SC (OFL), labels in Chinese (simple names, bigger)
FONT = ImageFont.truetype(CJK, 22)
BIG = ImageFont.truetype(CJK, 28)
CW, CH = 384, 216  # cell size of the 5 x 6 grids (was 320 x 180)
# simple names (user 2026-11-05); any label not listed is shown as written
ZH = {
    "SOURCE (real clip)": "原视频", "INSERTED, NO REACTION": "插入后不反应", "INPUT: pasted, source motion": "输入：贴入物体",
    "PHYSICS target (2D sim)": "物理目标（2D 仿真）", "FREEZE (null: stop at t)": "冻帧（空对照）",
    "EDITED, NO REACTION (editor input)": "编辑后不反应（输入）",
    "PHYSICS composite (R18, reference)": "物理合成（参照）", "PHYSICS composite (R18)": "物理合成（参照）",
    "D4 track model (R3)": "轨迹模型 D4", "D4g track model (R6)": "轨迹模型 D4g",
    "VACE-1.3B zero-shot edit": "VACE-1.3B 零样本", "VACE-14B zero-shot edit": "VACE-14B 零样本",
    "VACE-1.3B zero-shot (R22)": "VACE-1.3B 零样本",
    "VACE-1.3B continuation zs (R22)": "VACE 续写", "VACE-1.3B continuation zero-shot (R22)": "VACE 续写",
    "TI2V-5B from frame t, zs (R22)": "TI2V 图生视频", "TI2V-5B image-to-video zero-shot (R22)": "TI2V 图生视频",
    "H3 33B zero-shot edit (R22)": "H3 区域编辑·旧提示词", "H3 33B zero-shot (R22)": "H3 区域编辑·旧提示词",
    "H3 33B continuation, frozen t (R25b)": "H3 续接·冻帧",
    "H3 33B continuation, fixed inputs (R25d f3)": "H3 续接", "H3 33B continuation, fixed inputs (f3)": "H3 续接",
    "H3 33B continuation, f3 seed 2": "H3 续接 种子2",
    "H3 33B continuation, history (R24)": "H3 续接·轨迹提示词", "H3 33B continuation, frame t (R24)": "H3 只看t帧·轨迹提示词",
    "H3 33B, no edit (null, R24)": "H3 不编辑", "H3 33B, no edit (null)": "H3 不编辑",
    "v5: 1.3B LoRA, 2D synth (R8)": "v5 训练·2D合成", "v5 1.3B LoRA (R8)": "v5 训练·2D合成", "v5 1.3B LoRA (R8, 24 fps input)": "v5 训练·2D合成",
    "v6: 1.3B LoRA, real-look synth (R12)": "v6 训练·仿真外观", "v6 1.3B LoRA (R12)": "v6 训练·仿真外观", "v6 1.3B LoRA (R12, 24 fps input)": "v6 训练·仿真外观",
    "v7: 1.3B LoRA, Kubric (R15)": "v7 训练·Kubric", "v7 1.3B LoRA Kubric (R15)": "v7 训练·Kubric", "v7 1.3B LoRA Kubric (R15, 24 fps input)": "v7 训练·Kubric",
    "v7 + 2-stage repair (R16)": "v7 + 修复", "v7 + 2-stage repair (R16, 24 fps input)": "v7 + 修复",
    "physics + learned refiner (R17)": "物理 + 精修", "physics + learned refiner (R17, 24 fps input)": "物理 + 精修",
    "E0 = v7 (R20)": "E0（=v7）", "E0 = v7 full scale (R20)": "E0（=v7）", "E0 1.3B LoRA = v7 (R20)": "E0（=v7）",
    "E1: +real pseudo-pairs (R20)": "E1 加真实伪配对", "E1 (R20)": "E1 加真实伪配对", "E1 1.3B LoRA (R20)": "E1 加真实伪配对",
    "E2: future hidden (R20)": "E2 隐藏未来", "E2 future hidden (R20)": "E2 隐藏未来", "E2 future hidden (R20, 24 fps input)": "E2 隐藏未来",
    "E3: change-weighted loss (R20)": "E3 变化区加权", "E3 (R20)": "E3 变化区加权", "E3 1.3B LoRA (R20)": "E3 变化区加权",
    "E5: zone-consistent pairs (R20)": "E5 区域内配对", "E5 (R20)": "E5 区域内配对", "E5 1.3B LoRA (R20)": "E5 区域内配对",
    "E6: 3x data (R20)": "E6 三倍数据", "E6 (R20)": "E6 三倍数据", "E6 1.3B LoRA, 3x data (R20)": "E6 三倍数据",
    "E7a: wider zone (R20)": "E7a 更宽区域", "E7a (R20)": "E7a 更宽区域", "E7a 1.3B LoRA (R20)": "E7a 更宽区域",
    "E7b: wider zone + far pairs (R20)": "E7b 更宽+远配对", "E7b (R20)": "E7b 更宽+远配对", "E7b (R20, 24 fps input)": "E7b 更宽+远配对",
    "E9c 1.3B 1000 st (R22)": "E9c 1.3B 1000步", "E9c 1.3B LoRA 1000 st (R22)": "E9c 1.3B 1000步",
    "E9c 1.3B 2000 st (R22)": "E9c 1.3B 2000步", "E9c 1.3B LoRA 2000 st (R22)": "E9c 1.3B 2000步",
    "E9 VACE-14B LoRA (R22)": "E9 14B 训练", "E8 H3 33B LoRA (R22)": "E8 H3 训练",
    "B11 14B LoRA, state events (R23)": "B11 14B 状态事件",
}
NA = {"n/a: weights deleted 11-04 (scratch quota)": "无：权重已删除（11-04 配额）",
      "n/a: ran on 11 clips; weights deleted 11-04": "无：只跑过 11 段，权重已删除",
      "n/a: painted line, no object zone to edit": "无：画线没有可编辑区域",
      "n/a: repairs a physics render; none here": "无：需要物理渲染，这里没有",
      "n/a: refines a physics render; none here": "无：需要物理渲染，这里没有"}


def read_mp4(p, w, h):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24", width=w, height=h) for f in c.decode(video=0)])


def write_mp4(path, frames, fps):
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        st.options = {"crf": "20"}
        for f in frames:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def resize(v, w, h):
    v = np.asarray(v)
    if v.shape[1:3] == (h, w):
        return v
    return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.BILINEAR)) for f in v])


def fit(v, T):
    """pad with the last frame / cut to T frames"""
    if v is None:
        return None
    if len(v) >= T:
        return v[:T]
    return np.concatenate([v, np.repeat(v[-1:], T - len(v), 0)])


def cell(fr, label, w, h, after, kind):
    """kind: ref (grey label), zs (blue: zero-shot), lora (orange: trained), other (green), new (purple: added 11-05)"""
    label = ZH.get(label, label)
    if fr is None:
        im = Image.new("RGB", (w, h), (40, 40, 40))
        ImageDraw.Draw(im).text((10, h // 2 - 12), "这段没有跑", fill=(150, 150, 150), font=FONT)
    else:
        im = Image.fromarray(np.asarray(fr)).convert("RGB")
    d = ImageDraw.Draw(im)
    col = {"ref": (60, 60, 60), "zs": (20, 70, 160), "lora": (170, 80, 0), "other": (20, 120, 50), "new": (110, 40, 150)}[kind]
    tw = int(d.textlength(label, font=FONT)) + 12
    d.rectangle([0, 0, tw, 31], fill=col)
    d.text((6, 1), label, fill=(255, 255, 255), font=FONT)
    if after and fr is not None:
        d.rectangle([0, 0, w - 1, h - 1], outline=(220, 0, 0), width=3)
    return np.asarray(im)


def na_video(msg, w, h, T):
    """a grey cell that says why the method has no output here"""
    im = Image.new("RGB", (w, h), (40, 40, 40))
    ImageDraw.Draw(im).text((10, h // 2 - 12), NA.get(msg, msg), fill=(170, 170, 170), font=FONT)
    return np.repeat(np.asarray(im)[None], T, 0)


def compose(cols, T, te, w, h, ncol, title):
    """cols: list of (label, kind, video or None). Returns T frames of the grid with a title bar."""
    rows = -(-len(cols) // ncol)
    frames = []
    for f in range(T):
        after = f >= te
        cells = [cell(None if v is None else v[f], lab, w, h, after, k) for lab, k, v in cols]
        cells += [np.zeros((h, w, 3), np.uint8)] * (rows * ncol - len(cells))
        g = np.concatenate([np.concatenate(cells[r * ncol:(r + 1) * ncol], 1) for r in range(rows)], 0)
        bar = Image.new("RGB", (g.shape[1], 46), (0, 0, 0))
        d = ImageDraw.Draw(bar)
        d.text((10, 3), title, fill=(255, 255, 255), font=BIG)
        st = f"第 {f + 1}/{T} 帧   " + ("编辑之后（红框）" if after else "编辑之前")
        d.text((g.shape[1] - 14 - d.textlength(st, font=BIG), 3), st, fill=(255, 90, 90) if after else (180, 180, 180), font=BIG)
        frames.append(np.concatenate([np.asarray(bar), g], 0))
    return frames


def sheet(frames, te, path):
    T = len(frames)
    idx = sorted(set([max(te - 1, 0)] + [int(x) for x in np.linspace(te, T - 1, 5)]))
    ims = [Image.fromarray(frames[i]) for i in idx]
    W = 1600
    ims = [im.resize((W, int(im.height * W / im.width))) for im in ims]
    out = Image.new("RGB", (W, sum(im.height for im in ims)))
    y = 0
    for im in ims:
        out.paste(im, (0, y)); y += im.height
    out.save(path, quality=85)


# ---------------------------------------------------------------- set 1: 19 real clips
HV19 = RUNS / "r25/hv_r19/videos"  # held-out-format methods run on the 19 clips on 2026-11-04 (12 fps: frames doubled)
REAL19 = [
    ("PHYSICS composite (R18, reference)", "ref", lambda p: RUNS / "e2e_real/physics_pf3" / f"{p}.mp4"),
    ("D4 track model (R3)", "other", None),  # cropped from runs/review_r3
    ("VACE-1.3B zero-shot edit", "zs", lambda p: RUNS / "e2e_real/vace13_zs" / f"{p}.mp4"),
    ("VACE-14B zero-shot edit", "zs", lambda p: HV19 / "vace14_zs" / f"pair_{p}_s42.npz"),
    ("VACE-1.3B continuation zs (R22)", "zs", lambda p: HV19 / "cont_scene" / f"pair_{p}_s42.npz"),
    ("TI2V-5B from frame t, zs (R22)", "zs", lambda p: HV19 / "i2v_scene" / f"pair_{p}_s42.npz"),
    ("H3 33B zero-shot edit (R22)", "zs", lambda p: HV19 / "h3_zs" / f"pair_{p}_s42.npz"),
    ("H3 33B continuation, frozen t (R25b)", "zs", lambda p: RUNS / "r25/h3real19" / f"{p}__hist_s42.npz"),
    ("H3 33B continuation, fixed inputs (R25d f3)", "zs", lambda p: RUNS / "r25/h3real19" / f"{p}__f3_s42.npz"),
    ("H3 33B continuation, f3 seed 2", "zs", lambda p: RUNS / "r25/h3real19" / f"{p}__f3_s2.npz"),
    ("v5: 1.3B LoRA, 2D synth (R8)", "lora", lambda p: RUNS / "e2e_real/v5x06" / f"{p}.mp4"),
    ("v6: 1.3B LoRA, real-look synth (R12)", "lora", lambda p: RUNS / "e2e_real/v6x06" / f"{p}.mp4"),
    ("v7: 1.3B LoRA, Kubric (R15)", "lora", lambda p: RUNS / "e2e_real/v7x06" / f"{p}.mp4"),
    ("v7 + 2-stage repair (R16)", "lora", lambda p: RUNS / "e2e_real/repair_v7x06" / f"{p}.mp4"),
    ("physics + learned refiner (R17)", "other", lambda p: RUNS / "e2e_real/pf3_ring_r3" / f"{p}.mp4"),
    ("E0 = v7 (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e0" / f"{p}.mp4"),
    ("E1: +real pseudo-pairs (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e1" / f"{p}.mp4"),
    ("E2: future hidden (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e2" / f"{p}.mp4"),
    ("E3: change-weighted loss (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e3" / f"{p}.mp4"),
    ("E5: zone-consistent pairs (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e5" / f"{p}.mp4"),
    ("E6: 3x data (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e6" / f"{p}.mp4"),
    ("E7a: wider zone (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e7a" / f"{p}.mp4"),
    ("E7b: wider zone + far pairs (R20)", "lora", lambda p: RUNS / "e2e_real/r20_e7b" / f"{p}.mp4"),
    ("E9c 1.3B 1000 st (R22)", "lora", lambda p: HV19 / "e9c1000" / f"pair_{p}_s42.npz"),
    ("E9c 1.3B 2000 st (R22)", "lora", lambda p: HV19 / "e9c2000" / f"pair_{p}_s42.npz"),
    ("E9 VACE-14B LoRA (R22)", "lora", lambda p: HV19 / "e9" / f"pair_{p}_s42.npz"),
    ("E8 H3 33B LoRA (R22)", "lora", lambda p: HV19 / "e8" / f"pair_{p}_s42.npz"),
    ("B11 14B LoRA, state events (R23)", "lora", lambda p: HV19 / "b11_14b" / f"pair_{p}_s42.npz"),
]


def r3_learned(p, w, h):
    kf, vf = RUNS / "review_r3/key.json", RUNS / "review_r3/videos" / f"{p}.mp4"
    if not vf.exists():
        return None
    key = json.load(open(kf)).get(p)
    if key is None:
        return None
    i = "ABC".index([k for k, v in key.items() if v == "learned"][0])
    v = read_mp4(vf, 1920, 368)
    return resize(v[:, :, 640 * i:640 * (i + 1)], w, h)


def build_real19():
    w, h, T = CW, CH, 96  # 5 x 6 like section 0 (user 2026-11-04)
    d = OUT / "real19"; d.mkdir(parents=True, exist_ok=True)
    for p in sorted(x.name for x in (RUNS / "e2e_real_inputs_pf3").iterdir()):
        te = json.load(open(RUNS / "e2e_real_inputs_pf3" / p / "meta.json"))["t_e"]
        inp = RUNS / "e2e_real_inputs_pf3" / p
        cols = [("SOURCE (real clip)", "ref", read_mp4(inp / "src.mp4", w, h)),
                ("INSERTED, NO REACTION", "ref", read_mp4(inp / "none.mp4", w, h))]
        for lab, kind, fn in REAL19:
            if fn is None:
                v = r3_learned(p, w, h)
            else:
                f = fn(p)
                if not f.exists() and "/r20_e" in str(f):  # round-20 weights deleted 2026-11-04 (scratch quota)
                    v = na_video("n/a: ran on 11 clips; weights deleted 11-04", w, h, T)
                elif not f.exists():
                    v = None
                elif f.suffix == ".npz":
                    v = resize(np.load(f)["gen"], w, h)
                    if str(HV19) in str(f):
                        v = np.repeat(v, 2, 0)  # held-out format is 12 fps: frame k = window frame 2k
                else:
                    v = read_mp4(f, w, h)
            cols.append((lab, kind, fit(v, T)))
        cols = [(l, k, fit(v, T)) for l, k, v in cols]
        frames = compose(cols, T, te, w, h, 6, f"一、真实视频 {p} | 所有方法，种子 42（蓝 = 零样本，橙 = 训练过）")
        write_mp4(d / f"{p}.mp4", frames, 24)
        sheet(frames, te, d / f"{p}.jpg")
        print("real19", p, "cols with video:", sum(v is not None for _, _, v in cols), flush=True)


# ---------------------------------------------------------------- set 2: held-out pseudo-pairs (duck)
HV = RUNS / "v2/heldout/videos"
HELD = [
    ("VACE-1.3B zero-shot (R22)", "zs", lambda p: HV / "base_insert" / f"{p}_s42.npz"),
    ("VACE-1.3B continuation zero-shot (R22)", "zs", lambda p: RUNS / "ladder/heldout/videos/cont_scene" / f"{p}_s42.npz"),
    ("TI2V-5B image-to-video zero-shot (R22)", "zs", lambda p: RUNS / "ladder/heldout/videos/i2v_scene" / f"{p}_s42.npz"),
    ("H3 33B zero-shot (R22)", "zs", lambda p: RUNS / "h3/zs" / f"{p}_s42.npz"),
    ("E0 1.3B LoRA = v7 (R20)", "lora", lambda p: RUNS / "r20_heldout/videos/r20_e0" / f"{p}_s42.npz"),
    ("E1 1.3B LoRA (R20)", "lora", lambda p: RUNS / "r20_heldout/videos/r20_e1" / f"{p}_s42.npz"),
    ("E3 1.3B LoRA (R20)", "lora", lambda p: RUNS / "r20_heldout/videos/r20_e3" / f"{p}_s42.npz"),
    ("E5 1.3B LoRA (R20)", "lora", lambda p: HV / "e5" / f"{p}_s42.npz"),
    ("E6 1.3B LoRA, 3x data (R20)", "lora", lambda p: RUNS / "r20_heldout/videos/r20_e6" / f"{p}_s42.npz"),
    ("E7a 1.3B LoRA (R20)", "lora", lambda p: RUNS / "r20_heldout/videos/r20_e7a" / f"{p}_s42.npz"),
    ("E9c 1.3B LoRA 1000 st (R22)", "lora", lambda p: HV / "e9c1000" / f"{p}_s42.npz"),
    ("E9c 1.3B LoRA 2000 st (R22)", "lora", lambda p: HV / "e9c2000" / f"{p}_s42.npz"),
    ("E9 VACE-14B LoRA (R22)", "lora", lambda p: HV / "e9_2000" / f"{p}_s42.npz"),
    ("E8 H3 33B LoRA (R22)", "lora", lambda p: RUNS / "v2/heldout/videos_e8" / f"{p}_s42.npz"),
]
# added 2026-11-04 (every video 5 x 6 with every method). Video-input methods ran on the pairs doubled to 24 fps
# (runs/r25/inputs_held, scripts/r25_held_inputs.py); their outputs are subsampled back to 12 fps (every 2nd frame).
GH, HH = RUNS / "r25/gen_held", RUNS / "r25/hv_held/videos"
HELD2 = [
    ("VACE-14B zero-shot edit", "zs", lambda p: HH / "vace14_zs" / f"{p}_s42.npz", 1),
    ("H3 33B continuation, fixed inputs (f3)", "zs", lambda p: RUNS / "r25/h3f3_held" / f"{p[5:]}__f3_s42.npz", 2),
    ("H3 33B continuation, f3 seed 2", "zs", lambda p: RUNS / "r25/h3f3_held" / f"{p[5:]}__f3_s2.npz", 2),
    ("v5 1.3B LoRA (R8, 24 fps input)", "lora", lambda p: GH / "v5x06" / f"{p[5:]}.mp4", 2),
    ("v6 1.3B LoRA (R12, 24 fps input)", "lora", lambda p: GH / "v6x06" / f"{p[5:]}.mp4", 2),
    ("v7 1.3B LoRA Kubric (R15, 24 fps input)", "lora", lambda p: GH / "v7x06" / f"{p[5:]}.mp4", 2),
    ("v7 + 2-stage repair (R16, 24 fps input)", "lora", lambda p: GH / "repair_v7x06" / f"{p[5:]}.mp4", 2),
    ("physics + learned refiner (R17, 24 fps input)", "other", lambda p: GH / "ring_r3" / f"{p[5:]}.mp4", 2),
    ("E2 future hidden (R20, 24 fps input)", "lora", lambda p: GH / "e2" / f"{p[5:]}.mp4", 2),
    ("E7b (R20, 24 fps input)", "lora", lambda p: GH / "e7b" / f"{p[5:]}.mp4", 2),
    ("B11 14B LoRA, state events (R23)", "lora", lambda p: HH / "b11_14b" / f"{p}_s42.npz", 1),
]


def build_heldout():
    w, h = CW, CH  # 5 x 6 like section 0
    d = OUT / "heldout"; d.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        p = f"pair_piq_ball_hits_duck_center_{i:04d}"
        z = np.load(ROOT / "data/pairs_real/test_heldout" / f"{p}.npz")
        te, T = int(z["t_e"]), len(z["cond"])
        cond = z["cond"]
        cols = [("SOURCE (real clip)", "ref", resize(z["source"], w, h)),
                ("INPUT: pasted, source motion", "ref", resize(cond, w, h)),
                ("PHYSICS target (2D sim)", "ref", resize(z["target"], w, h)),
                ("FREEZE (null: stop at t)", "ref", resize(np.concatenate([cond[:te], np.repeat(cond[te:te + 1], T - te, 0)]), w, h))]
        for lab, kind, fn in HELD:
            f = fn(p)
            v = fit(resize(np.load(f)["gen"], w, h), T) if f.exists() else None
            if v is None and "h3/zs" in str(f) and not (RUNS / "r25/zones_held" / f"{p}.npz").exists():
                v = na_video("n/a: painted line, no object zone to edit", w, h, T)
            cols.append((lab, kind, v))
        for lab, kind, fn, step in HELD2:
            f = fn(p)
            v = None
            if f.exists():
                v = resize(np.load(f)["gen"], w, h) if f.suffix == ".npz" else read_mp4(f, w, h)
                v = fit(v[::step], T)
            cols.append((lab, kind, v))
        frames = compose(cols, T, te, w, h, 6, f"二、留出伪配对 {p[5:]} | 所有方法，种子 42（蓝 = 零样本，橙 = 训练过）")
        write_mp4(d / f"{p[5:]}.mp4", frames, 12)
        sheet(frames, te, d / f"{p[5:]}.jpg")
        print("heldout", p, "cols with video:", sum(v is not None for _, _, v in cols), flush=True)


# ---------------------------------------------------------------- set 3: round 24 (labelled; view after the blind review)
def build_r24():
    R = RUNS / "r24"
    w, h = 640, 360
    d = OUT / "r24_labelled"; d.mkdir(parents=True, exist_ok=True)
    spec = json.load(open(R / "items.json"))
    for it in spec["items"]:
        a, b = R / "gen" / f"{it['id']}__hist_s42.npz", R / "gen" / f"{it['id']}__frame_s42.npz"
        n = R / "gen" / f"null__{it['clip']}__null_s42.npz"
        if not (a.exists() and b.exists()):
            continue
        src = np.load(R / "src24" / f"{it['clip']}.npy", mmap_mode="r")
        te = int(round(it["t_e"] * 24 / 30))
        edited = np.asarray(Image.open(R / "edits" / f"{it['id']}.png").convert("RGB").resize((w, h)))
        hist, frm = np.load(a)["gen"], np.load(b)["gen"]
        null = np.load(n)["gen"] if n.exists() else None
        T = min(len(src), len(hist), len(frm))
        cols = [("SOURCE (real clip)", "ref", resize(src[:T], w, h)),
                (f"EDITED FRAME t ({it['op']}, Qwen-Image-2.1)", "ref", np.repeat(edited[None], T, 0)),
                ("H3 33B, no edit (null)", "zs", fit(resize(null, w, h), T) if null is not None else None),
                ("H3 33B zero-shot, with history", "zs", resize(hist[:T], w, h)),
                ("H3 33B zero-shot, edited frame only", "zs", resize(frm[:T], w, h))]
        frames = compose(cols, T, te, w, h, 3, f"round 24 | {it['id']} ({it['op']}) | Qwen edit of frame t + H3 continuation")
        write_mp4(d / f"{it['id']}.mp4", frames, 24)
        sheet(frames, te, d / f"{it['id']}.jpg")
        print("r24", it["id"], flush=True)


# ---------------------------------------------------------------- set 4: round 25, every method on the same Qwen-box edits
R25 = RUNS / "r25"
R25_ITEMS = {"piq_ball_hits_duck_center__0": "duck_add", "piq_ball_hits_nothing_center__0": "nothing_add",
             "piq_balls_collide_center__0": "collide_add", "piq_two_balls_pass_center__0": "pass_add",
             "piq_ball_train_center__0": "train_add", "piq_roll_front_box_center__0": "front_add",
             "piq_ball_rolls_on_glass_center__0": "glass_add", "piq_ball_ramp_center__0": "ramp_add",
             "piq_ball_hits_duck_center__0__del": "duck_del", "piq_ball_hits_duck_center__0__rep": "duck_rep"}


def _gen(name):
    return ("gen", name)


def _hv(name):
    return ("hv", name)


R25_COLS = [  # (label, kind, source)
    ("PHYSICS composite (R18)", "ref", ("in", "physics")),
    ("D4g track model (R6)", "other", ("in", "learned")),
    ("VACE-1.3B zero-shot edit", "zs", _gen("vace13_zs")),
    ("VACE-14B zero-shot edit", "zs", _hv("vace14_zs")),
    ("VACE-1.3B continuation zs (R22)", "zs", _hv("cont_scene")),
    ("TI2V-5B from frame t, zs (R22)", "zs", _hv("i2v_scene")),
    ("H3 33B zero-shot edit (R22)", "zs", _hv("h3_zs")),
    ("H3 33B continuation, history (R24)", "zs", ("r24", "hist")),
    ("H3 33B continuation, frame t (R24)", "zs", ("r24", "frame")),
    ("v5 1.3B LoRA (R8)", "lora", _gen("v5x06")),
    ("v6 1.3B LoRA (R12)", "lora", _gen("v6x06")),
    ("v7 1.3B LoRA Kubric (R15)", "lora", _gen("v7x06")),
    ("v7 + 2-stage repair (R16)", "lora", _gen("repair_v7x06")),
    ("physics + learned refiner (R17)", "other", _gen("ring_r3")),
    ("E0 = v7 full scale (R20)", "lora", _gen("e0")),
    ("E1 (R20)", "lora", _gen("e1")),
    ("E2 future hidden (R20)", "lora", _gen("e2")),
    ("E3 (R20)", "lora", _gen("e3")),
    ("E5 (R20)", "lora", _gen("e5")),
    ("E6 (R20)", "lora", _gen("e6")),
    ("E7a (R20)", "lora", _gen("e7a")),
    ("E7b (R20)", "lora", _gen("e7b")),
    ("E9c 1.3B 1000 st (R22)", "lora", _hv("e9c1000")),
    ("E9c 1.3B 2000 st (R22)", "lora", _hv("e9c2000")),
    ("E9 VACE-14B LoRA (R22)", "lora", _hv("e9")),
    ("E8 H3 33B LoRA (R22)", "lora", _hv("e8")),
    ("B11 14B LoRA, state events (R23)", "lora", _hv("b11_14b")),
]


R24_SET = ["collide_add", "collide_del", "collide_rep", "pass_add", "train_del", "inbox_add", "inbox_del", "domino_add",
           "domino_del", "carom_a_add", "carom_b_add", "carom_b_del"]  # round-24 edits without a section-0 grid
CL_ITEMS = {"piq_ball_hits_duck_center__0__cl": "duck_add_cl", "piq_ball_ramp_center__0__cl": "ramp_add_cl",
            "piq_ball_train_center__0__cl": "train_add_cl"}


def _f3(path_fn, label):
    return (label, "zs", ("npz", path_fn))


GRIDS = {  # set -> (out dir, items {pair: item id}, inputs dir of a pair, gen dir, hv dir of a pair, column overrides, title)
    "r25": ("r25", R25_ITEMS, lambda p: R25 / ("inputs2" if p.endswith(("__del", "__rep")) else "inputs") / p, R25 / "gen",
            lambda p: R25 / ("hv2" if p.endswith(("__del", "__rep")) else "hv"),
            {8: _f3(lambda p, i: R25 / "h3f3_s0" / f"{p}__f3_s42.npz", "H3 33B continuation, fixed inputs (R25d f3)")},
            "〇 {name} | 同一个编辑 × 所有方法，种子 42（紫 = 11-05 补的）"),
    "r25cl": ("r25cl", CL_ITEMS, lambda p: R25 / "inputs3" / p, R25 / "gen3", lambda p: R25 / "hv3",
              {7: _f3(lambda p, i: R25 / "h3real19" / f"{p}__f3_s42.npz", "H3 33B continuation, fixed inputs (f3)"),
               8: _f3(lambda p, i: R25 / "h3real19" / f"{p}__f3_s2.npz", "H3 33B continuation, f3 seed 2")},
              "〇b {name} | 纸箱放在球滚过的路线上 | 所有方法，种子 42"),
    "r24": ("r24_labelled", {i: i for i in R24_SET}, lambda p: R25 / "inputs_r24" / p, R25 / "gen_r24", lambda p: R25 / "hv_r24",
            {0: ("H3 33B, no edit (null, R24)", "zs", ("r24null", None)),
             1: _f3(lambda p, i: R25 / "h3f3_r24" / f"{p}__f3_s42.npz", "H3 33B continuation, fixed inputs (f3)"),
             12: ("v7 + 2-stage repair (R16)", "lora", ("na", "n/a: repairs a physics render; none here")),
             13: ("physics + learned refiner (R17)", "other", ("na", "n/a: refines a physics render; none here"))},
            "三 {name} | 所有方法，种子 42（这些编辑没有物理合成和轨迹）"),
}


ITEM_ZH = {"duck_add": "鸭子·加纸箱", "duck_del": "鸭子·删掉鸭子", "duck_rep": "鸭子·鸭子换成铁壶铃", "ramp_add": "斜坡·加纸箱",
           "train_add": "一排球·加纸箱", "nothing_add": "空桌·加纸箱", "glass_add": "玻璃·加纸箱", "front_add": "白箱前·加纸箱",
           "collide_add": "两球对撞·加纸箱", "pass_add": "两球交错·加纸箱",
           "duck_add_cl": "鸭子·加纸箱（在路线上）", "ramp_add_cl": "斜坡·加纸箱（在路线上）", "train_add_cl": "一排球·加纸箱（在路线上）",
           "collide_del": "两球对撞·删黄球", "collide_rep": "两球对撞·黄球换保龄球", "train_del": "一排球·删两个球",
           "inbox_add": "滚进箱子·加纸箱", "inbox_del": "滚进箱子·删绿箱", "domino_add": "多米诺·加纸箱", "domino_del": "多米诺·删绿块",
           "carom_a_add": "台球A·加木块", "carom_b_add": "台球B·加木块", "carom_b_del": "台球B·删红球"}


def _npz(f, w, h, rep=1):
    if not f.exists():
        return None
    v = resize(np.load(f)["gen"], w, h)
    return np.repeat(v, rep, 0) if rep > 1 else v


def r25_neutral(cols, pair, w, h, T):
    """11-05 (prompts too outcome-heavy; the delete input): the zero-shot zone-edit cell now shows the run with the
    pair's neutral prompt; the old generic-prompt run ("a new object ... collide with it or are blocked by it") moves to a
    sixth row, and the duck delete gets the delete-from-every-frame input and its H3 continuations there."""
    hv = R25 / ("hv2" if pair.endswith(("__del", "__rep")) else "hv") / "videos"
    i = next(k for k, c in enumerate(cols) if c[0] == "H3 33B zero-shot edit (R22)")
    old = cols[i]
    cols[i] = ("H3 区域编辑·中性提示词", "new", fit(_npz(hv / "h3_zs_np" / f"pair_{pair}_s42.npz", w, h, 2), T))
    extra = [("H3 区域编辑·旧提示词", "zs", old[2])]
    if pair.endswith("__del"):
        dd = RUNS / "r26/diag"
        extra += [("输入·整段删除（从没有鸭子）", "new", fit(read_mp4(dd / "inputs_del" / f"{pair}all/none.mp4", w, h), T)),
                  ("H3 续接·整段删除", "new", fit(_npz(dd / "h3" / f"{pair}all__f3_s42.npz", w, h), T)),
                  ("H3 续接·整段删除 种子2", "new", fit(_npz(dd / "h3" / f"{pair}all__f3_s2.npz", w, h), T))]
    return cols, extra


def build_r26():
    """round 26: box size S / M / L on the ball's path, H3 continuation; ramp also without the ramp sentence in the prompt"""
    O = RUNS / "r26"
    d = OUT / "r26_size"; d.mkdir(parents=True, exist_ok=True)
    NAME = {"duck": "鸭子", "nothing": "空桌", "ramp": "斜坡", "train": "一排球", "front": "白箱前", "glass": "玻璃"}
    SZ = {"S": "小", "M": "中", "L": "大"}
    for n in NAME:
        ramp = n == "ramp"
        w, h = (384, 216) if ramp else (480, 270)
        T = 96
        cols = []
        for sz in "SML":
            ip = O / "inputs" / f"{n}_{sz}"
            te = json.load(open(ip / "meta.json"))["t_e"]
            cols += [("原视频", "ref", fit(read_mp4(ip / "src.mp4", w, h), T)),
                     (f"{SZ[sz]}纸箱·输入", "ref", fit(read_mp4(ip / "none.mp4", w, h), T)),
                     (f"{SZ[sz]}纸箱·H3", "zs", fit(_npz(O / "h3" / f"{n}_{sz}__f3_s42.npz", w, h), T)),
                     (f"{SZ[sz]}纸箱·H3 种子2", "zs", fit(_npz(O / "h3" / f"{n}_{sz}__f3_s2.npz", w, h), T))]
            if ramp:
                cols += [(f"{SZ[sz]}·提示词去掉斜坡", "new", fit(_npz(O / "diag/h3" / f"ramp_{sz}__f3_s42.npz", w, h), T)),
                         (f"{SZ[sz]}·去掉斜坡 种子2", "new", fit(_npz(O / "diag/h3" / f"ramp_{sz}__f3_s2.npz", w, h), T))]
        title = f"〇c {NAME[n]}·纸箱大小 小/中/大 | H3 续接" + ("（紫 = 提示词里去掉“斜坡”一句）" if ramp else "")
        frames = compose(cols, T, te, w, h, 6 if ramp else 4, title)
        write_mp4(d / f"{n}.mp4", frames, 24)
        sheet(frames, te, d / f"{n}.jpg")
        print("r26", n, flush=True)


R27 = {"dominos_duck_del": ("多米诺·删掉中间的鸭子", "倒下的多米诺不再被挡住，推倒左边那组"),
       "dominos_gap_add": ("多米诺·在空隙里加一块", "连锁越过空隙，推倒左边那组"),
       "basket_del_t2": ("篮球·删掉筐", "球落到空桌上，弹起再滚开"),
       "duck_box_water_t2": ("鸭子·盒子换成一碗水", "鸭子掉进水里溅起水花，浮在水面"),
       "basket_del": ("篮球·删掉筐（作废：t 在松手之前）", "球落到空桌上，弹起再滚开"),
       "duck_box_water": ("鸭子·换成一碗水（作废：t 在松手之前）", "鸭子掉进水里溅起水花，浮在水面"),
       "kettle_del": ("壶铃·删掉壶铃", "球直接撞到鸭子，把它撞倒或推开"),
       "kettle_cup": ("壶铃·换成空纸杯", "球把轻的纸杯撞倒或撞开（原视频里壶铃把球挡回）"),
       "rolloff_book": ("滚落·桌边加一本书", "球撞到书弹回，不再滚下桌"),
       "behind_glass_t2": ("白盒·换成玻璃盒", "球从玻璃盒后面滚过时一直看得见"),
       "behind_glass": ("白盒·换成玻璃盒（作废：t 在球进画面之前）", "球从玻璃盒后面滚过时一直看得见")}


def build_r27():
    """round 27: varied edits on Physics-IQ scenes, Qwen edit in every frame + H3 continuation (neutral prompt), 2 seeds"""
    O = RUNS / "r27"
    d = OUT / "r27"; d.mkdir(parents=True, exist_ok=True)
    w, h, T = 480, 270, 96
    for iid, (name, exp) in R27.items():
        ip = O / "inputs" / iid
        if not (ip / "none.mp4").exists():
            continue
        te = json.load(open(ip / "meta.json"))["t_e"]
        cols = [("原视频", "ref", fit(read_mp4(ip / "src.mp4", w, h), T)),
                ("编辑后（每一帧都改）", "ref", fit(read_mp4(ip / "none.mp4", w, h), T)),
                ("H3 续接", "zs", fit(_npz(O / "h3" / f"{iid}__f3_s42.npz", w, h), T)),
                ("H3 续接 种子2", "zs", fit(_npz(O / "h3" / f"{iid}__f3_s2.npz", w, h), T))]
        frames = compose(cols, T, te, w, h, 4, f"四 {name} | 应有：{exp}")
        write_mp4(d / f"{iid}.mp4", frames, 24)
        sheet(frames, te, d / f"{iid}.jpg")
        print("r27", iid, "cols with video:", sum(v is not None for _, _, v in cols), flush=True)


R28A = {"duck_hit": ("球撞鸭子", "鸭子被推动一点，球弹回"), "ball_train": ("球撞一排球", "灰球撞上黑球，橙球被弹出去"),
        "stick_dominos": ("木棍推多米诺", "整排多米诺倒下"), "duck_dominos": ("鸭子和多米诺", "右边多米诺倒下，停在鸭子处"),
        "cradle": ("牛顿摆", "一端撞击，另一端的球摆出去"), "stack_release": ("松开积木塔", "积木塔倒下，散落在桌上"),
        "ball_block_fall": ("球和积木下落", "球和积木掉到垫子上"), "basket_fall": ("篮球掉进筐", "篮球落进筐里"),
        "duck_box_fall": ("鸭子掉进盒子", "鸭子落进盒子")}
R28B = {"duck": "球撞鸭子", "nothing": "空桌", "train": "球撞一排球", "front": "白盒子前", "glass": "玻璃板"}
R28C = {"basket_del_t2": ("篮球·删掉筐（提示词去掉“悬挂”）", "球落到空桌上，弹起再滚开"),
        "duck_box_water_t2": ("鸭子·换成一碗水（提示词去掉“悬挂”）", "鸭子掉进水里，浮在水面")}


def build_r28():
    """round 28: A = H3 on the unedited real clip (can it start motion at all); B = paper cup vs box on the ball's path
    (both in every frame); C = the round-27 drops with "hangs above" -> "is above" in the prompt"""
    O = RUNS / "r28"
    d = OUT / "r28"; d.mkdir(parents=True, exist_ok=True)
    w, h, T = 480, 270, 96
    g = lambda p, s: fit(_npz(O / "h3" / f"{p}__f3_s{s}.npz", w, h), T)  # noqa: E731
    def shifted(p, s):  # arm A's window starts 8.75 source frames (= 7 frames at 24 fps) before arm D's: align on D's clock
        v = _npz(O / "h3" / f"{p}__f3_s{s}.npz", w, h)
        return None if v is None else fit(v[7:], T)
    for name, (zh, real) in R28A.items():
        ip = O / "inputs_d" / f"D_{name}"
        real_v = fit(read_mp4(ip / "src.mp4", w, h), T)
        cols = [("真实视频（没有编辑）", "ref", real_v),
                ("长前缀（12帧）H3", "zs", shifted(f"A_{name}", 42)), ("长前缀 H3 种子2", "zs", shifted(f"A_{name}", 2)),
                ("真实视频（同上）", "ref", real_v),
                ("短前缀（5帧）H3", "new", g(f"D_{name}", 42)), ("短前缀 H3 种子2", "new", g(f"D_{name}", 2))]
        frames = compose(cols, T, 4, w, h, 3, f"五A {zh}（不编辑）| 真实：{real}")
        write_mp4(d / f"A_{name}.mp4", frames, 24); sheet(frames, 4, d / f"A_{name}.jpg")
    for n, zh in R28B.items():
        cols = []
        for obj, oz, kind in (("box", "纸箱", "zs"), ("cup", "纸杯", "new")):
            p = f"B_{obj}_{n}"
            cols += [(f"{oz}·输入", "ref", fit(read_mp4(O / "inputs" / p / "none.mp4", w, h), T)),
                     (f"{oz}·H3", kind, g(p, 42)), (f"{oz}·H3 种子2", kind, g(p, 2))]
        frames = compose(cols, T, T_E28, w, h, 3, f"五B {zh} | 纸箱应挡住球，纸杯应被撞倒或推开")
        write_mp4(d / f"B_{n}.mp4", frames, 24); sheet(frames, T_E28, d / f"B_{n}.jpg")
    for iid, (zh, exp) in R28C.items():
        p = f"C_{iid}"
        cols = [("输入", "ref", fit(read_mp4(O / "inputs" / p / "none.mp4", w, h), T)),
                ("旧提示词 H3（第27轮）", "zs", fit(_npz(RUNS / "r27/h3" / f"{iid}__f3_s42.npz", w, h), T)),
                ("新提示词 H3", "new", g(p, 42)), ("新提示词 H3 种子2", "new", g(p, 2))]
        frames = compose(cols, T, T_E28, w, h, 4, f"五C {zh} | 应有：{exp}")
        write_mp4(d / f"{p}.mp4", frames, 24); sheet(frames, T_E28, d / f"{p}.jpg")
    print("r28 done", flush=True)


R29 = {"A_ball_train": ("球撞一排球", "灰球撞上黑球，橙球被弹出去"), "A_ball_block_fall": ("球和积木下落", "球和积木掉到垫子上"),
       "A_duck_box_fall": ("鸭子掉进盒子", "鸭子落进盒子"), "A_stack_release": ("松开积木塔", "积木塔倒下，散落在桌上"),
       "A_duck_hit": ("球撞鸭子", "鸭子被推动一点，球弹回"), "B_cup_duck": ("纸杯·鸭子场景", "纸杯被撞倒或推开"),
       "B_cup_train": ("纸杯·一排球场景", "纸杯被撞倒或推开")}


def build_r29():
    """round 29: H3 fixes on the round-28 failures -- native keyframe (K), outcome prompt (O), more seeds (S)"""
    d = OUT / "r29"; d.mkdir(parents=True, exist_ok=True)
    w, h, T = 480, 270, 96
    g = lambda f: fit(_npz(f, w, h), T)  # noqa: E731
    for p, (zh, exp) in R29.items():
        ref = fit(read_mp4(RUNS / "r28/inputs" / p / ("src.mp4" if p.startswith("A_") else "none.mp4"), w, h), T)
        cols = [("真实视频" if p.startswith("A_") else "输入（纸杯每帧都在）", "ref", ref),
                ("原来的 H3（中性提示词）", "zs", g(RUNS / "r28/h3" / f"{p}__f3_s42.npz")),
                ("原来的 H3 种子2", "zs", g(RUNS / "r28/h3" / f"{p}__f3_s2.npz")),
                ("H3 官方关键帧方式", "new", g(RUNS / "r29/h3_kf" / f"{p}__kf_s42.npz")),
                ("官方关键帧 种子2", "new", g(RUNS / "r29/h3_kf" / f"{p}__kf_s2.npz")),
                ("多试种子 3", "zs", g(RUNS / "r29/h3_seed" / f"{p}__f3_s3.npz")),
                ("提示词写明结果", "other", g(RUNS / "r29/h3_out" / f"{p}__f3_s42.npz")),
                ("写明结果 种子2", "other", g(RUNS / "r29/h3_out" / f"{p}__f3_s2.npz")),
                ("多试种子 4", "zs", g(RUNS / "r29/h3_seed" / f"{p}__f3_s4.npz"))]
        frames = compose(cols, T, 8, w, h, 3, f"六 {zh} | 真实 / 应有：{exp}")
        write_mp4(d / f"{p}.mp4", frames, 24); sheet(frames, 8, d / f"{p}.jpg")
    print("r29 done", flush=True)



def build_r29m():
    """round 29 v2: the same 0.5 s real prefix continued by three models -- H3 33B (round 28), Cosmos-Predict2.5-14B, Wan2.1-VACE-14B"""
    d = OUT / "r29m"; d.mkdir(parents=True, exist_ok=True)
    w, h, T = 480, 270, 96
    g = lambda f: fit(_npz(f, w, h), T)  # noqa: E731
    names = {**{k: v[0] for k, v in R28A.items()}}
    for ip in sorted((RUNS / "r28/inputs").iterdir()):
        p = ip.name
        if p.startswith("C_"):
            continue
        ref = fit(read_mp4(ip / ("src.mp4" if p.startswith("A_") else "none.mp4"), w, h), T)
        lab = "真实视频" if p.startswith("A_") else "输入"
        cols = [(lab, "ref", ref), ("H3 33B", "zs", g(RUNS / "r28/h3" / f"{p}__f3_s42.npz")), ("H3 种子2", "zs", g(RUNS / "r28/h3" / f"{p}__f3_s2.npz")),
                (lab + "（同上）", "ref", ref), ("Cosmos-Predict2.5 14B", "new", g(RUNS / "r29/cosmos" / f"{p}__cos_s42.npz")),
                ("Cosmos 种子2", "new", g(RUNS / "r29/cosmos" / f"{p}__cos_s2.npz")),
                (lab + "（同上）", "ref", ref), ("Wan2.1-VACE 14B", "other", g(RUNS / "r29/wan" / f"{p}__wan_s42.npz")),
                ("Wan 种子2", "other", g(RUNS / "r29/wan" / f"{p}__wan_s2.npz"))]
        if p.startswith("A_"):
            title = f"七 {R28A[p[2:]][0]}（不编辑）| 真实：{R28A[p[2:]][1]}"
        else:
            obj, n = p.split("_")[1], p.split("_", 2)[2]
            title = f"七 {R28B[n]}·{'纸箱' if obj == 'box' else '纸杯'} | {'应挡住球' if obj == 'box' else '应被撞倒或推开'}"
        frames = compose(cols, T, 8, w, h, 3, title)
        write_mp4(d / f"{p}.mp4", frames, 24); sheet(frames, 8, d / f"{p}.jpg")
    print("r29m done", flush=True)


def build_r30():
    """round 30: the 7 round-29 failures with the outcome written by a VLM (V), plus a predicted end frame (L),
    or the real end frame with the hand-written outcome (Lo, unedited items only)"""
    d = OUT / "r30"; d.mkdir(parents=True, exist_ok=True)
    w, h, T = 480, 270, 96
    g = lambda f: fit(_npz(f, w, h), T)  # noqa: E731
    still = lambda f: np.repeat(np.asarray(Image.open(f).convert("RGB").resize((w, h)))[None], T, 0)  # noqa: E731
    for p, (zh, exp) in R29.items():
        ref = fit(read_mp4(RUNS / "r28/inputs" / p / ("src.mp4" if p.startswith("A_") else "none.mp4"), w, h), T)
        r = RUNS / "r30"
        lo_end = r / "end_real" / f"{p}.png"
        cols = [("真实视频" if p.startswith("A_") else "输入（纸杯每帧都在）", "ref", ref),
                ("VLM 写结果", "new", g(r / "h3_v7" / f"{p}__f3_s42.npz")),
                ("VLM 写结果 种子2", "new", g(r / "h3_v7" / f"{p}__f3_s2.npz")),
                ("给的结尾帧：图像编辑画的", "ref", still(r / "end_pred" / f"{p}.png")),
                ("VLM 结果 + 画的结尾帧", "other", g(r / "h3_L" / f"{p}__L_s42.npz")),
                ("画的结尾帧 种子2", "other", g(r / "h3_L" / f"{p}__L_s2.npz")),
                ("给的结尾帧：真实最后一帧", "ref", still(lo_end) if lo_end.exists() else na_video("无：编辑过的片段没有真实结尾", w, h, T)),
                ("手写结果 + 真实结尾帧", "zs", g(r / "h3_Lo" / f"{p}__Lo_s42.npz")),
                ("真实结尾帧 种子2", "zs", g(r / "h3_Lo" / f"{p}__Lo_s2.npz"))]
        frames = compose(cols, T, 8, w, h, 3, f"八 {zh} | 真实 / 应有：{exp}")
        write_mp4(d / f"{p}.mp4", frames, 24); sheet(frames, 8, d / f"{p}.jpg")
    print("r30 done", flush=True)

T_E28 = 8
GONE = {"e8","e9", "e9c1000", "e9c2000", "v5x06", "v6x06", "v7x06", "repair_v7x06", "ring_r3",
        "e0", "e1", "e2", "e3", "e5", "e6", "e7a", "e7b"}  # LoRA weights deleted 2026-11-04 17:49 (scratch at 99.5 %)


def build_grid(which):
    w, h, T = CW, CH, 96
    sub, items, inp_fn, gen_dir, hv_fn, over, title = GRIDS[which]
    d = OUT / sub; d.mkdir(parents=True, exist_ok=True)
    spec = {it["id"]: it for it in json.load(open(RUNS / "r24/items.json"))["items"]}
    cols_spec = [over.get(k, c) for k, c in enumerate(R25_COLS)]
    for pair, iid in items.items():
        inp = inp_fn(pair)
        if not (inp / "none.mp4").exists():
            continue
        te = json.load(open(inp / "meta.json"))["t_e"]
        it = spec[iid]
        t24 = int(round(it["t_e"] * 24 / 30))
        s0 = t24 - te  # the 96-frame window starts here on the round-24 24 fps timeline
        edited = np.asarray(Image.open(RUNS / "r24/edits" / f"{iid}.png").convert("RGB").resize((w, h)))
        op = it["op"]
        cols = [("SOURCE (real clip)", "ref", read_mp4(inp / "src.mp4", w, h)),
                (f"第 t 帧编辑后（{ {'add': '加', 'delete': '删', 'replace': '换'}[op] }）", "ref", np.repeat(edited[None], T, 0)),
                ("EDITED, NO REACTION (editor input)", "ref", read_mp4(inp / "none.mp4", w, h))]
        for lab, kind, (src, name) in cols_spec:
            v = None
            if src == "in":
                f = inp / f"{name}.mp4"
                v = read_mp4(f, w, h) if f.exists() else None
            elif src == "gen":
                f = gen_dir / name / f"{pair}.mp4"
                v = read_mp4(f, w, h) if f.exists() else None
            elif src == "hv":
                f = hv_fn(pair) / "videos" / name / f"pair_{pair}_s42.npz"
                if f.exists():
                    v = np.repeat(resize(np.load(f)["gen"], w, h), 2, 0)  # 12 fps -> the 24 fps window
            elif src in ("r24", "r24null"):
                f = RUNS / "r24/gen" / (f"{iid}__{name}_s42.npz" if src == "r24" else f"null__{it['clip']}__null_s42.npz")
                if f.exists():
                    v = resize(np.load(f)["gen"][max(s0, 0):s0 + T], w, h)
            if v is None and src in ("gen", "hv") and name in GONE:
                v = na_video("n/a: weights deleted 11-04 (scratch quota)", w, h, T)
            elif src == "na":  # the method needs an input this set does not have
                v = na_video(name, w, h, T)
            elif src == "npz":
                f = name(pair, iid)
                if f.exists():
                    v = resize(np.load(f)["gen"], w, h)
            cols.append((lab, kind, fit(v, T)))
        cols = [(l, k, fit(v, T)) for l, k, v in cols]
        if which == "r25":  # 11-05: the zero-shot zone edit with the pair's neutral prompt replaces the generic-prompt cell
            cols, extra = r25_neutral(cols, pair, w, h, T)
            cols += extra
        frames = compose(cols, T, te, w, h, 6, title.format(iid=iid, op=op, pair=pair, name=ITEM_ZH.get(iid, iid)))
        write_mp4(d / f"{iid}.mp4", frames, 24)
        sheet(frames, te, d / f"{iid}.jpg")
        print(which, iid, "cols with video:", sum(v is not None for _, _, v in cols), "/", len(cols), flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["real19", "heldout", "r24"]
    for s in which:
        if s in GRIDS:  # r25 (section 0), r25cl (25h), r24 (section 3): 5 x 6, every method (user 2026-11-04)
            build_grid(s)
        else:
            {"real19": build_real19, "heldout": build_heldout, "r24_5cell": build_r24, "r26": build_r26, "r27": build_r27, "r28": build_r28, "r29": build_r29, "r29m": build_r29m, "r30": build_r30}[s]()