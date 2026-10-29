"""Round 22: held-out / Physics 101 evaluation of a zone-masked editor with BOTH track scores (v1 = chamfer on all
foreground, v2 = chamfer on the foreground outside the pasted object's rest region + obj_change; scripts/track_v2.py),
preservation and seam (eval_ladder.metrics). Generation as eval_ladder.gen_edit (gs 5, 30 steps, output composited into
cond outside the zone). The first --save videos are kept (npz); everything else is only scored.
Usage: eval_v2.py NAME LORA|base OUT_JSON [--dir D --shard k --nsh n --seed 42 --save 12 --prompt insert|scene --max N]
Modes none / physics give the reference rows without a model."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import eval_ladder as L  # noqa: E402
import eval_pcve_paste as E  # noqa: E402
from track_v2 import track2  # noqa: E402
from zone import coverage, zone_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("lora", help="LoRA dir, 'base', 'none' or 'physics'")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dir", type=Path, default=R / "data/pairs_real/test_heldout")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nsh", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", type=int, default=12)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--prompt", choices=["insert", "scene"], default="insert")
    a = ap.parse_args()
    files = sorted(a.dir.glob("pair_*.npz"))[a.shard::a.nsh]
    if a.max:
        files = files[: a.max]
    pipe = None
    if a.lora not in ("none", "physics"):
        from diffusers import WanVACEPipeline
        pipe = WanVACEPipeline.from_pretrained(R / "weights" / os.environ.get("VACE_MODEL", "Wan2.1-VACE-1.3B-diffusers"), torch_dtype=torch.bfloat16).to("cuda")
        if a.lora != "base":
            pipe.load_lora_weights(a.lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
            pipe.set_adapters(["x"], [1.0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, f in enumerate(files):
        d = np.load(f)
        te, src, cond, tgt, im = int(d["t_e"]), d["source"], d["cond"], d["target"], d["insert_mask"]
        z = zone_mask(src, cond, te)
        L.PROMPT = L.scene_prompt(f.stem) if a.prompt == "scene" else E.PROMPT
        if a.lora == "none":
            g = cond
        elif a.lora == "physics":
            g = tgt
        else:
            g = L.gen_edit(pipe, cond, z, a.seed)
        if pipe is not None and k < a.save:
            sd = a.out.parent / "videos" / a.name
            sd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sd / f"{f.stem}_s{a.seed}.npz", gen=g)
        m = L.metrics(g, cond, tgt, te, z)
        v2 = track2(g, cond, tgt, te, im)
        m.update(v2 or {"rel_mover": None, "obj_change": None, "obj_change_tgt": None})
        m.update({"pair": f.stem, "name": a.name, "lora": a.lora, "prompt": a.prompt, "seed": a.seed, "t_e": te,
                  "cov06": coverage(zone_mask(src, cond, te, dilate_frac=0.06), cond, tgt, te)["coverage"]})
        rows.append(m)
        print(f.stem, a.name, "miss" if m["miss"] else f"v1 {m['rel_zone']:+.3f} v2 {m['rel_mover']:+.3f} oc {m['obj_change']:.2f}/{m['obj_change_tgt']:.2f} pres {m['pres']:.1f}", flush=True)
        a.out.write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main()
