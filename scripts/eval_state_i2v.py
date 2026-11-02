"""Round 23 B12: the cheapest route to an event at t. TI2V-5B image-to-video from frame t_e with the action or neutral prompt, no training, 73 frames
at 24 fps taken every second frame (3 s, same time scale as the 12 fps pairs). Two outputs per clip: NAME = spliced after the prefix (whole frame
regenerated), NAME_z = the same generation composited into the zone (filmed pixels outside). Scored as eval_state.py.
Usage: eval_state_i2v.py NAME OUT_JSON --mode text|generic [--dir D --seed 42]"""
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
import state_score as SC  # noqa: E402

GENERIC = "A static camera films a table top. Nothing changes; the scene stays the same until the end of the video."
GH, GW = 480, 832


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", default="text", choices=("text", "generic"))
    ap.add_argument("--dir", type=Path, default=R / "data/pairs_state/b9")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    files = sorted(a.dir.glob("pair_*.npz"))
    rows = json.loads(a.out.read_text()) if a.out.exists() else []
    done = {r["pair"] for r in rows if r["name"] == a.name}
    todo = [f for f in files if f.stem not in done]
    print(f"{a.name}: {len(done)} rows, {len(todo)} to do", flush=True)
    if not todo:
        return
    from diffusers import WanImageToVideoPipeline
    pipe = WanImageToVideoPipeline.from_pretrained(R / "weights/Wan2.2-TI2V-5B-Diffusers", torch_dtype=torch.bfloat16).to("cuda")
    vd = R / "runs/b9/videos"
    for f in todo:
        d = SC.load_state_pair(f)
        te, S, T, R_, z2, meta = d["t_e"], d["source"], d["target"], d["insert_mask"], d["zone"], d["meta"]
        prompt = meta["prompt"] if a.mode == "text" else GENERIC
        n = len(T) - te
        img = Image.fromarray(T[te]).resize((GW, GH), Image.BICUBIC)
        g = pipe(image=img, prompt=prompt, negative_prompt="", height=GH, width=GW, num_frames=2 * (n - 1) + 1, num_inference_steps=30,
                 guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(a.seed), output_type="np").frames[0]
        g = (np.clip(g, 0, 1) * 255).round().astype(np.uint8)[::2]
        H, W = T.shape[1:3]
        g = np.stack([np.array(Image.fromarray(x).resize((W, H), Image.LANCZOS)) for x in g])
        full = np.concatenate([T[:te], g])
        zc = T.copy()
        for k in range(te, len(T)):
            zc[k] = np.where(z2[..., None], full[k], T[k])
        for nm, v in ((a.name, full), (a.name + "_z", zc)):
            m = SC.score(v, S, T, te, R_, z2, int(meta["e1"]))
            if m is None:
                continue
            m.update({"pair": f.stem, "name": nm, "mode": a.mode, "seed": a.seed, "cls": meta["cls"], "label": meta["label"], "e1": meta["e1"]})
            rows.append(m)
            sd = vd / nm
            sd.mkdir(parents=True, exist_ok=True)
            buf, off = SC.enc_video(v)
            np.savez(sd / f"{f.stem}.npz", gen=buf, off=off)
        print(f.stem, a.name, f"final {rows[-2]['final']:.2f} bg {rows[-2]['bg']:.1f}", flush=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=0))
        os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
