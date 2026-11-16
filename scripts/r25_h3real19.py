"""Round 25b: MiniMax-H3 (33B, zero-shot) continuation on the 19 real-clip insertions of rounds 3-20
(runs/e2e_real_inputs_pf3/<pair>/none.mp4: 960x544, 24 fps, 96 frames, the shaded primitive pasted from t_e on),
so section 1 of the comparison page gets an H3 column. Same procedure as the round-24 "hist" arm (scripts/r24_h3.py):
pinned = the real prefix [0, t_e) + frame t_e (with the insertion), held to the end of its latent group; the rest
generated, full frame, no zone. Prompt = clip scene text (round 24) + one sentence naming the inserted object + the
round-24 TAIL; never states the outcome.
Out: runs/r25/h3real19/<pair>__hist_s42.npz (gen: 96 x 360 x 640 x 3 uint8, t_e, pinned_frames); prompts in
runs/r25/h3real19/prompts/<pair>.pt. Claims as r24_h3 (several workers may share the list).
Usage (venv sgr_vdn_h3): r25_h3real19.py [--shard i/n] [--seed 42] [--steps 50] [--prompts-only] [--arms hist,f1,f2] [--piq]

Input-fix arms (2026-11-04, ), one change each, same seed:
  f1 = pinned frames are the real frames with the insert pasted (none.mp4) up to the end of t_e's latent group; the hist
       arm repeated frame t_e there, i.e. it pinned the scene frozen for hold - t_e frames (4 of 12 at t_e = 8)
  f2 = f1 + a rewritten prompt: the scene and objects only (no source trajectory such as "rolls straight across the
       table" / "in its path", which describe the unedited outcome), the insert named as a solid rigid object; still
       no outcome. Out <pair>__{f1,f2}_s<seed>.npz, prompts in prompts_f2/.
  f3 = f2 with the insert sentence matched to its look ("a small solid blue cube"): f2's "solid blue wooden block"
       turned the cube into a large slab / tall block in 3 of 9 clips (the ramp scene has a blue yoga block).
  f4 = f3 + a soft contact shadow under the pasted primitive (frames >= t_e; none for the painted line): in f3 every
       remaining pass-through had the ball passing IN FRONT of the object, consistent with an unreadable ground contact."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch

sys.path.insert(0, "/path/to/project/scripts")
import r24_h3 as RH  # noqa: E402  (puts the patched VDN diffusers and h3_edit on sys.path)
H = RH.H

ROOT = Path("/path/to/project")
INP = ROOT / "runs/e2e_real_inputs_pf3"
OUT = ROOT / "runs/r25/h3real19"
CAROM = ("A fixed camera films a carom billiards match in a sports hall from above and behind. Balls roll on the blue "
         "table; players and spectators stand around.")
OBJ = {"box": "A small blue box stands on the surface.", "ball": "A blue ball lies still on the surface.",
       "plank": "A long magenta plank lies flat on the surface.", "stroke": "A thick magenta line is painted on the surface."}


SCENE2 = {
    "piq_ball_hits_nothing": "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa. Two small balls rest near the back edge. An orange ball rolls on the table.",
    "piq_ball_ramp": "A fixed camera films a light wooden table indoors. A brown cardboard ramp leans on a blue block on the right side of the table. A yellow tennis ball rolls on the table.",
    "piq_ball_rolls_on_glass": "A fixed camera films a wooden table indoors against a white wall. A sheet of glass lies on the right part of the table and sticks out beyond its edge. A blue ball rolls on the table.",
    "piq_ball_train": "A fixed camera films a light wooden coffee table indoors. A grey ball, a dark ball and an orange ball are on the table, and the balls are moving.",
    "piq_roll_front_box": "A fixed camera films a light wooden table indoors with a white box standing at the back. A dark ball rolls on the table.",
    "piq_roll_in_box": "A fixed camera films a light wooden table indoors. A large open dark green box lies on its side on the right. A dark ball rolls on the table.",
    "piq_ball_hits_duck": "A fixed camera films a light wooden coffee table indoors in front of a yellow sofa. A yellow rubber duck stands on the right side of the table. A dark ball rolls on the table.",  # round 25h
    "wc_carom": CAROM,  # round 25f: same neutral scene text as 25b (it already names no trajectory)
}
OBJ2 = {"box": "A solid blue wooden block stands on the table; it is a real, rigid object.",
        "ball": "A heavy blue ball rests on the table; it is a real, rigid object.",
        "plank": "A long magenta wooden stick lies flat on the table; it is a real, rigid object.",
        "stroke": "A thick magenta line is painted on the table surface."}


OBJ3 = {"box": "A small solid blue cube stands on the table; it is a real, rigid object.",
        "ball": "A blue ball rests on the table; it is a real, rigid object.",
        "plank": "A long thin magenta stick lies flat on the table; it is a real, rigid object.",
        "stroke": "A thick magenta line is painted on the table surface."}


OBJ_CL = "A small brown cardboard box stands on the table; it is a real, rigid object."  # round 25h (the Qwen box)


def prompts_cl(pairs):
    """round 25h: pairs <clip>__0__cl of runs/r25/inputs3 (the Qwen cardboard box on the contact line), f3 feeding"""
    out = {}
    for p in pairs:
        if (INP / p / "prompt.txt").exists():  # comparison-page sets: neutral per-pair text (scripts/r25_r24_inputs.py)
            out[p] = (INP / p / "prompt.txt").read_text().strip() + RH.TAIL
            continue
        cid = p.split("__")[0]
        out[p] = SCENE2[next(b for b in SCENE2 if cid.startswith(b))] + " " + OBJ_CL + RH.TAIL
    return out


def prompts2(pairs, obj=OBJ2):
    man = json.load(open(ROOT / "data/real_eval/manifest.json"))
    clips = {c["id"]: c for c in (man["clips"] if isinstance(man, dict) else man)}
    out = {}
    for p in pairs:
        cid, k = p.rsplit("__", 1)
        base = next(b for b in SCENE2 if cid.startswith(b))
        out[p] = SCENE2[base] + " " + obj[clips[cid]["interventions"][int(k)]["type"]] + RH.TAIL
    return out


def scene(clip, clips):
    if clip in clips:
        return clips[clip]
    base = clip.rsplit("_", 1)[0]  # _left / _right views of a round-24 clip
    for k, v in clips.items():
        if k.rsplit("_", 1)[0] == base:
            return v
    return CAROM if clip.startswith("wc_carom") else "A fixed camera films a table indoors where a ball rolls."


def prompts(pairs):
    r24 = json.load(open(ROOT / "runs/r24/items.json"))["clips"]
    man = json.load(open(ROOT / "data/real_eval/manifest.json"))
    clips = {c["id"]: c for c in (man["clips"] if isinstance(man, dict) else man)}
    out = {}
    for p in pairs:
        cid, k = p.rsplit("__", 1)
        iv = clips[cid]["interventions"][int(k)]
        out[p] = scene(cid, r24) + " " + OBJ[iv["type"]] + RH.TAIL if hasattr(RH, "TAIL") else None
    return out


def encode(texts, sub="prompts"):
    sys.path.insert(0, "/path/to/project/scripts")
    import r24_prompts as RP
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration
    (OUT / sub).mkdir(parents=True, exist_ok=True)
    todo = {k: v for k, v in texts.items() if not (OUT / sub / f"{k}.pt").exists()}
    if not todo:
        return
    te = Qwen3VLForConditionalGeneration.from_pretrained(H.UP, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(H.UP, subfolder="tokenizer")
    proc = AutoProcessor.from_pretrained(H.UP, subfolder="processor")
    for k, text in todo.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            emb = RP.get_qwen3vl_prompt_embeds(te, proc, ids, {}, text_encoder_layer=50, device="cuda", dtype=torch.bfloat16)
        torch.save({"prompt_embeds": emb[0].cpu(), "text_token_tags": torch.full((len(ids),), RP.MINIMAX_H3_TEXT_TAG, dtype=torch.long),
                    "text": text}, OUT / sub / f"{k}.pt")
        print("prompt", k, len(ids), text, flush=True)
    del te
    torch.cuda.empty_cache()


def add_shadow(none, src, t_e, kind, strength=0.55):
    """Soft contact shadow for the pasted primitive in frames >= t_e (none for the painted line). Footprint = where none
    and src differ at t_e (none = src + the static paste). Box / ball: a flattened blurred ellipse at the base; plank /
    stick: the footprint shifted down a few px and blurred. Never darkens the (eroded) insert interior."""
    from PIL import Image, ImageFilter
    if kind == "stroke":
        return none
    d = (np.abs(none[t_e].astype(np.int16) - src[t_e].astype(np.int16)).max(-1) > 30).astype(np.uint8) * 255
    m = np.asarray(Image.fromarray(d).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(5))) > 127
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return none
    keep = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(7))) > 127
    h_o, w_o = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    H, W = m.shape
    if kind == "plank":
        S = np.zeros_like(m)
        S[4:] = m[:-4]
        S = np.asarray(Image.fromarray(S.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(3))) / 255.0
    else:
        yb = ys.max()
        bottom = xs[ys >= yb - max(2, h_o // 6)]
        cx = bottom.mean()
        yy, xx = np.mgrid[0:H, 0:W]
        E = ((xx - cx) / (0.62 * w_o)) ** 2 + ((yy - (yb - 0.04 * h_o)) / (0.16 * h_o + 2)) ** 2 <= 1
        S = np.asarray(Image.fromarray(E.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(float(max(2.0, 0.07 * w_o))))) / 255.0
    S = np.where(keep, 0.0, S)
    f = (1 - strength * np.clip(S * 1.3, 0, 1))[..., None]
    out = none.copy()
    for k in range(t_e, len(none)):
        out[k] = (none[k] * f).round().astype(np.uint8)
    return out


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--prompts-only", action="store_true")
    ap.add_argument("--arms", default="hist")
    ap.add_argument("--piq", action="store_true")
    ap.add_argument("--out", default="", help="output dir under the repo (default runs/r25/h3real19); pair names collide across input sets")
    ap.add_argument("--inject", type=float, default=0.0, help="round 55b: soft source injection at this sigma (src.mp4 of each pair)")
    ap.add_argument("--distilled", action="store_true", help="8-step DMD VDN-H3 (h3_edit.load_vdn8); pass --steps 8")
    ap.add_argument("--inp", default="", help="round 25h: another inputs dir (runs/r25/inputs3, pairs <clip>__0__cl); f3 feeding only")
    ap.add_argument("--zone", default="", help="round 58b: dir of <pair>.npz (zone: packed bool T x 360 x 640, True = "
                    "generate); cond becomes the full none.mp4 and tokens outside the zone are pinned to it")
    ap.add_argument("--free", default="", help="round 105: dir of <pair>.npz (free: packed bool T x 360 x 640): inside the "
                    "zone, tokens here start from pure noise (no injected pixels) and H3 draws them (r24_h3.run free)")
    ap.add_argument("--free-sigma", type=float, default=0.0, help="round 99h: free tokens start from <pair>/free_src.mp4 "
                    "noised to this sigma (a weak layout hint) instead of pure noise")
    ap.add_argument("--obj", default="", help="round 108: dir of <pair>.npz (obj: packed bool T x 360 x 640, body pixels "
                    "of the edited video): tokens touching a body in any frame of their latent group are never free")
    ap.add_argument("--clock", type=float, default=0.0, help="round 58d: with --zone, soft dual clock: tokens outside "
                    "the zone follow none.mp4 (re-noised each step) while sigma > this, then run free (r24_h3.run clock)")
    ap.add_argument("--ifv2v", type=float, default=0.0, help="round 58d: as --flowedit with one fixed noise draw (IF-V2V "
                    "rule, lambda 1), sigma_max = this")
    ap.add_argument("--flowedit", type=float, default=0.0, help="round 58c: FlowEdit from src.mp4 (all frames) with "
                    "sigma_max = this; source pass pins src.mp4's prefix, target pass none.mp4's (r24_h3.run_flowedit)")
    a = ap.parse_args()
    global INP, OUT
    if a.inp:
        INP = ROOT / a.inp
    if a.out:
        OUT = ROOT / a.out
    import r24_prompts as RP
    RH.TAIL = RP.TAIL
    if os.environ.get("R25_TAIL"):  # round 111
        RH.TAIL = " " + os.environ["R25_TAIL"].strip()
    pairs = sorted(d.name for d in INP.iterdir() if (d / "none.mp4").exists())
    if a.piq:
        pairs = [p for p in pairs if p.startswith("piq_")]
    arms = a.arms.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.inp:
        encode(prompts_cl(pairs), "prompts_cl")
    else:
        encode(prompts(pairs))
    if "f2" in arms and not a.inp:
        encode(prompts2(pairs), "prompts_f2")
    if {"f3", "f4", "f5"} & set(arms) and not a.inp:
        encode(prompts2(pairs, OBJ3), "prompts_f3")
    man = json.load(open(ROOT / "data/real_eval/manifest.json"))
    kinds = {c["id"]: [iv["type"] for iv in c["interventions"]] for c in (man["clips"] if isinstance(man, dict) else man)}
    if a.prompts_only:
        return
    i, n = map(int, a.shard.split("/"))
    js = [(p, arm) for k, p in enumerate(pairs) for arm in arms
          if k % n == i and not (OUT / f"{p}__{arm}_s{a.seed}.npz").exists()
          and (arm != "f5" or (ROOT / "runs/r25/harm" / f"{p}.npz").exists())]  # f5 only where an edit passed the check
    print("todo", len(js), flush=True)
    if not js:
        return
    dev = "cuda"
    tr = H.load_vdn8(dev) if a.distilled else         RH.MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = RH.AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for p, arm in js:
        dst = OUT / f"{p}__{arm}_s{a.seed}.npz"
        if dst.exists() or not RH.claim(dst):
            continue
        none = read(INP / p / "none.mp4")
        t_e = json.load(open(INP / p / "meta.json"))["t_e"]
        if arm == "f4":
            cid, k = p.rsplit("__", 1)
            none = add_shadow(none, read(INP / p / "src.mp4"), t_e, kinds[cid][int(k)])
        if arm == "f5":  # round 25f: the Qwen-Image-2.1 'make it a real object' edit of frame t_e, added to every frame >= t_e
            dl = np.load(ROOT / "runs/r25/harm" / f"{p}.npz")["delta"].astype(np.float32)
            none = none.copy()
            none[t_e:] = (none[t_e:].astype(np.float32) + dl).round().clip(0, 255).astype(np.uint8)
        T = len(none)
        pr = torch.load(OUT / ("prompts_cl" if (p.endswith("__cl") or a.inp) else {"f2": "prompts_f2", "f3": "prompts_f3", "f4": "prompts_f3", "f5": "prompts_f3"}.get(arm, "prompts")) / f"{p}.pt", map_location="cpu", weights_only=False)
        emb, tags = pr["prompt_embeds"].to(dev, torch.bfloat16), pr["text_token_tags"]
        groups = H.latent_frames_of(RH.align_num_frames(T, 17, 5))
        hold = max(next(gr for gr in groups if t_e in gr)) + 1
        if arm == "hist":  # round-25b arm: frame t_e repeated up to the hold point (pins a short freeze)
            cond = np.concatenate([none[:t_e], np.repeat(none[t_e:t_e + 1], T - t_e, 0)])
        else:  # f1 / f2: the real frames with the insert pasted up to the hold point, no freeze
            cond = np.concatenate([none[:hold], np.repeat(none[hold - 1:hold], T - hold, 0)])
        kw = {"inject": read(INP / p / "src.mp4"), "inject_sigma": a.inject} if a.inject > 0 else {}
        if a.zone:
            cond = none
            if a.clock > 0:
                kw["clock"] = a.clock
            kw["zone"] = np.unpackbits(np.load(ROOT / a.zone / f"{p}.npz")["zone"])[: T * 360 * 640].reshape(T, 360, 640).astype(bool)
            if a.free and (ROOT / a.free / f"{p}.npz").exists():
                kw["free"] = np.unpackbits(np.load(ROOT / a.free / f"{p}.npz")["free"])[: T * 360 * 640].reshape(T, 360, 640).astype(bool)
                if a.free_sigma > 0 and (INP / p / "free_src.mp4").exists():
                    kw["free_src"], kw["free_sigma"] = read(INP / p / "free_src.mp4"), a.free_sigma
                if a.obj and (ROOT / a.obj / f"{p}.npz").exists():
                    kw["obj"] = np.unpackbits(np.load(ROOT / a.obj / f"{p}.npz")["obj"])[: T * 360 * 640].reshape(T, 360, 640).astype(bool)
        t0 = time.time()
        if a.flowedit > 0 or a.ifv2v > 0:
            src = read(INP / p / "src.mp4")
            cs = np.concatenate([src[:hold], np.repeat(src[hold - 1:hold], T - hold, 0)])
            out = RH.run_flowedit(tr, vae, emb, tags, cs, cond, src, hold, a.steps, a.seed, dev,
                                  sigma_max=a.flowedit or a.ifv2v, fixed_noise=a.ifv2v > 0)
        else:
            out = RH.run(tr, vae, emb, tags, cond, hold, a.steps, a.seed, dev, **kw)
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=out, t_e=t_e, pinned_frames=hold)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(p, arm, f"T {T} t_e {t_e} pinned {hold}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
