"""Round 30 arms L / Lo (venv sgr_vdn_h3): f3 feeding (12 pinned in-video frames) + H3's own LAST-keyframe conditioning
(L2VA keyframe rows, the official layout; prompt opens with the L2VA instruction line, the end image shown to the text
encoder as <Picture 1>). Prompt text after the instruction = the round-28 scene line + an outcome sentence + TAIL.
  L : end image = runs/r30/end_pred/<pair>.png (Qwen-Image-2.1 drawing of the VLM prediction), outcome = the VLM prediction
  Lo: end image = runs/r30/end_real/<pair>.png (the real last window frame), outcome = round 29's hand-written outcome
Steps: encode ARM -> runs/r30/h3_<arm>/prompts/<pair>.pt ; run ARM --seed S -> runs/r30/h3_<arm>/<pair>__<arm>_s<S>.npz"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/path/to/project/scripts")
import r24_h3 as RH  # noqa: E402
import r24_prompts as RP  # noqa: E402
import r25_h3real19 as R25  # noqa: E402
import r29_kf as K  # noqa: E402
import r29_setup as S29  # noqa: E402  (ITEMS: hand-written outcomes)

H = RH.H
ROOT = Path("/path/to/project")
INP = ROOT / "runs/r28/inputs"
O = ROOT / "runs/r30"
L2VA = "How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the 3.96-second mark of the target video."
ITEMS = list(S29.ITEMS)


def pairs(arm):
    return [p for p in ITEMS if (O / ("end_pred" if arm == "L" else "end_real") / f"{p}.png").exists()]


def encode(arm):
    pred = json.load(open(O / "pred.json"))
    out = O / f"h3_{arm}" / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    for p in pairs(arm):
        dst = out / f"{p}.pt"
        if dst.exists():
            continue
        outcome = pred[p] if arm == "L" else S29.ITEMS[p]
        prompt = L2VA + "\n" + (INP / p / "prompt.txt").read_text().strip() + " " + outcome + RP.TAIL
        img = O / ("end_pred" if arm == "L" else "end_real") / f"{p}.png"
        subprocess.run([sys.executable, "src/inference/encode_keyframes.py", "--prompt", prompt, "--last", str(img),
                        "--out", str(dst), "--model_root", str(H.UP), "--vae_root", str(H.UP)], cwd=K.VENDOR, check=True)
        pr = torch.load(dst, map_location="cpu", weights_only=False)
        print(arm, p, pr["keyframe_anchors"], pr["height"], pr["width"], flush=True)


def run(arm, seed, steps=50):
    out = O / f"h3_{arm}"
    todo = [p for p in pairs(arm) if not (out / f"{p}__{arm}_s{seed}.npz").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    dev = "cuda"
    tr = RH.MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = RH.AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for p in todo:
        dst = out / f"{p}__{arm}_s{seed}.npz"
        if dst.exists() or not RH.claim(dst):
            continue
        none = R25.read(INP / p / "none.mp4")
        t_e = json.load(open(INP / p / "meta.json"))["t_e"]
        T = len(none)
        pr = torch.load(out / "prompts" / f"{p}.pt", map_location="cpu", weights_only=False)
        emb, tags = pr["prompt_embeds"].to(dev, torch.bfloat16), pr["text_token_tags"]
        groups = H.latent_frames_of(RH.align_num_frames(T, 17, 5))
        hold = max(next(gr for gr in groups if t_e in gr)) + 1
        cond = np.concatenate([none[:hold], np.repeat(none[hold - 1:hold], T - hold, 0)])
        t0 = time.time()
        gen = K.run_kf(tr, vae, emb, tags, pr["condition_latents"][0], cond, hold, steps, seed, dev, anchors=pr["keyframe_anchors"])
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=gen, t_e=t_e, pinned_frames=hold)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(p, arm, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("arm")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    encode(a.arm) if a.step == "encode" else run(a.arm, a.seed)
