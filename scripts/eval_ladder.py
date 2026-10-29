"""Round 22: the context ladder -- how much of the consequence comes from each piece of context the editor sees?

Three levels, same backbone (VACE-1.3B, no LoRA unless given), same prompt, same seed, same score:
  i2v  : the edited frame t alone (no history, no delta): VACE first-frame generation of the frames from t on,
         spliced after the untouched prefix cond[:t]. The full frame is regenerated.
  cont : the edited prefix cond[:t+1] (history; the delta only as a sudden appearance): VACE continuation with every
         frame after t fully masked (grey, so nothing of the source future leaks). Full frame regenerated.
  edit : the editor as in eval_heldout_pairs.py (history + source future + explicit zone; outside the zone copied).
  none / physics: reference points for the metrics.
Metrics per pair (after t): track rel on the raw output (rel_full); track rel on the output composited into cond
outside the zone (rel_zone: consequence ability alone); pres = mean |gen - target| over pixels that the target leaves
unchanged (|target - cond| <= 30; what a splice must preserve); seam = mean |gen[t] - gen[t-1]| vs the same for cond.
Usage: eval_ladder.py NAME MODE LORA|base OUT_JSON [--dir D --shard k --nsh n --seed 42 --save 8]"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import eval_pcve_paste as E  # noqa: E402
from eval_heldout_pairs import track  # noqa: E402
from zone import coverage, zone_mask  # noqa: E402

GREY = Image.new("RGB", (E.W, E.H), (128, 128, 128))
BLACK = Image.new("L", (E.W, E.H), 0)
WHITE = Image.new("L", (E.W, E.H), 255)
GENERIC = ("A fixed camera films a real scene. The objects already in the scene keep moving exactly as real-world physics "
           "dictates: a moving object keeps going until it touches something, then stops, bounces off or pushes it. "
           "Nothing new appears, nothing disappears and nothing else changes.")
SCENE = ("A fixed camera films a light wooden table indoors. A small dark ball rolls slowly across the table towards "
         "a yellow rubber duck and a small object standing on the table. Nothing else is in the scene and nothing "
         "else changes; the ball keeps rolling until it touches something, then stops or bounces off.")
TAIL = " Nothing else is in the scene and nothing else changes; a moving object keeps going until it touches something, then stops, bounces off or pushes it."
SCENES = {  # exact scene descriptions per scenario (diag 2026-10-28: VACE continuation and TI2V only work with these)
    "ball_hits_duck": SCENE,
    "ball_train": "A fixed camera films a light wooden table indoors with a yellow rubber duck. Several small dark balls roll in a line across the table towards a small object standing on the table." + TAIL,
    "roll_front_box": "A fixed camera films a light wooden table indoors with a white cardboard box. A small dark ball rolls across the table in front of the box towards a small object standing on the table." + TAIL,
    "ball_ramp": "A fixed camera films a light wooden table indoors with a cardboard ramp and a blue block. A yellow tennis ball rolls down from the ramp across the table towards a small object standing on the table." + TAIL,
    "carom": "A fixed camera films a carom billiard table. A billiard ball rolls across the cloth towards another ball or a small object standing on the table." + TAIL,
    "p101": "A fixed camera looks straight down at a table covered with plain paper, with a ramp on the left. An object slides down the ramp from the left onto the table and towards a block resting on the table." + TAIL,
}


def scene_prompt(stem):
    for k, v in SCENES.items():
        if k in stem:
            return v
    return GENERIC
NEUTRAL = ("A realistic video of objects on a table, filmed by a static camera. The objects move and interact "
           "according to real-world physics; nothing else changes.")


PROMPT = E.PROMPT  # overridden by --prompt
GH, GW = E.H, E.W  # generation size, overridden by --hw (inputs are upsampled, outputs downsampled back to E.H x E.W)


def run(pipe, video, mask, n, seed):
    if (GH, GW) != (E.H, E.W):
        video = [im.resize((GW, GH), Image.BICUBIC) for im in video]
        mask = [im.resize((GW, GH), Image.NEAREST) for im in mask]
    g = pipe(video=video, mask=mask, prompt=PROMPT, negative_prompt="", height=GH, width=GW, num_frames=n,
             num_inference_steps=30, guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(seed), output_type="np").frames[0]
    g = (np.clip(g, 0, 1) * 255).round().astype(np.uint8)
    if (GH, GW) != (E.H, E.W):
        g = np.stack([np.array(Image.fromarray(x).resize((E.W, E.H), Image.LANCZOS)) for x in g])
    return g


def gen_i2v(pipe, cond, te, seed):
    n = E.T - te
    n4 = n if n % 4 == 1 else n + (4 - (n - 1) % 4)  # VACE needs 4k+1 frames
    g = run(pipe, [Image.fromarray(cond[te])] + [GREY] * (n4 - 1), [BLACK] + [WHITE] * (n4 - 1), n4, seed)
    return np.concatenate([cond[:te], g[:n]])


def gen_cont(pipe, cond, te, seed):
    vid = [Image.fromarray(x) for x in cond[: te + 1]] + [GREY] * (E.T - te - 1)
    msk = [BLACK] * (te + 1) + [WHITE] * (E.T - te - 1)
    g = run(pipe, vid, msk, E.T, seed)
    return np.concatenate([cond[: te + 1], g[te + 1:]])


def gen_edit(pipe, cond, z, seed):
    g = run(pipe, [Image.fromarray(x) for x in cond], [Image.fromarray(r.astype(np.uint8) * 255) for r in z], E.T, seed)
    return np.where(z[..., None], g, cond)


def metrics(g, cond, tgt, te, z):
    gf, cf, tf = (x.astype(np.float32) for x in (g, cond, tgt))
    unchanged = np.abs(tf[te:] - cf[te:]).max(-1) <= 30
    pres = float(np.abs(gf[te:] - tf[te:]).mean(-1)[unchanged].mean()) if unchanged.any() else None
    seam = float(np.abs(gf[te] - gf[te - 1]).mean()) if te > 0 else None
    seam_ref = float(np.abs(cf[te] - cf[te - 1]).mean()) if te > 0 else None
    t_full = track(g, cond, tgt, te)
    t_zone = track(np.where(z[..., None], g, cond), cond, tgt, te)
    return {"pres": pres, "seam": seam, "seam_ref": seam_ref,
            "rel_full": None if t_full is None else t_full[0], "D_full": None if t_full is None else t_full[1],
            "rel_zone": None if t_zone is None else t_zone[0], "D_zone": None if t_zone is None else t_zone[1],
            "D_none": None if t_full is None else t_full[2], "miss": t_full is None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("mode", choices=["i2v", "cont", "edit", "none", "physics"])
    ap.add_argument("lora")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dir", type=Path, default=R / "data/pairs_real/test_heldout")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nsh", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", type=int, default=8)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--prompt", choices=["insert", "neutral", "empty", "scene", "generic"], default="insert",
                    help="insert = E.PROMPT (the editor's), neutral = generic scene, empty = '', scene = exact description of the held-out clips")
    ap.add_argument("--hw", type=int, nargs=2, default=None, metavar=("H", "W"), help="generation size, e.g. 480 832")
    a = ap.parse_args()
    global PROMPT, GH, GW
    PROMPT = {"insert": E.PROMPT, "neutral": NEUTRAL, "empty": "", "scene": SCENE, "generic": GENERIC}[a.prompt]
    if a.hw:
        GH, GW = a.hw
    files = sorted(a.dir.glob("pair_*.npz"))[a.shard::a.nsh]
    if a.max:
        files = files[: a.max]
    pipe = None
    if a.mode in ("i2v", "cont", "edit"):
        from diffusers import WanVACEPipeline
        pipe = WanVACEPipeline.from_pretrained(R / "weights" / os.environ.get("VACE_MODEL", "Wan2.1-VACE-1.3B-diffusers"), torch_dtype=torch.bfloat16).to("cuda")
        if a.lora != "base":
            pipe.load_lora_weights(a.lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
            pipe.set_adapters(["x"], [1.0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, f in enumerate(files):
        d = np.load(f)
        te, src, cond, tgt = int(d["t_e"]), d["source"], d["cond"], d["target"]
        z = zone_mask(src, cond, te)
        if a.prompt == "scene":
            PROMPT = scene_prompt(f.stem)
        if a.mode == "none":
            g = cond
        elif a.mode == "physics":
            g = tgt
        elif a.mode == "i2v":
            g = gen_i2v(pipe, cond, te, a.seed)
        elif a.mode == "cont":
            g = gen_cont(pipe, cond, te, a.seed)
        else:
            g = gen_edit(pipe, cond, z, a.seed)
        if pipe is not None and k < a.save:
            sd = a.out.parent / "videos" / a.name
            sd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sd / f"{f.stem}_s{a.seed}.npz", gen=g)
        m = metrics(g, cond, tgt, te, z)
        m.update({"pair": f.stem, "name": a.name, "mode": a.mode, "seed": a.seed, "t_e": te,
                  "cov06": coverage(zone_mask(src, cond, te, dilate_frac=0.06), cond, tgt, te)["coverage"]})
        rows.append(m)
        print(f.stem, a.name, "miss" if m["miss"] else f"full {m['rel_full']:+.3f} zone {m['rel_zone']:+.3f} pres {m['pres']:.1f} seam {m['seam']:.1f}/{m['seam_ref']:.1f}", flush=True)
        a.out.write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
