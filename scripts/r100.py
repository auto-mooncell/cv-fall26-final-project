"""Round 100: the real-clip removal workflow Z built its condition video by warp-pasting ONE Qwen-Image-edited frame into
every frame. Under a handheld camera the patch drifts (r50b_T3rm: half the removed cup stays, seams); where something
moves through the removed object's area the static patch hides it (r50_P141rm: the falling white box turns translucent).
Its prompt (round-49 layer text) also prescribes motion (r50b_D4rm: "continues to topple ... crossing the gap where the
dominoes were removed": H3 draws the removed dominoes back).
Fix, render-route removals only (routing unchanged; remover-route clips keep their output):
  condition = ROSE's video removal of the object (runs/r51/rose/<clip>__s42.npz, the baseline run with our SAM 2 track)
  Z100  : + static round-84-style caption of the ROSE frame t_e + 8 (Qwen3-VL-32B), no motion words
  Z100L : + the round-82 prompt unchanged (isolates the condition fix)
  region = the round-82 zone; H3 f3 feeding, seeds 42 / 2 / 3.
  capframes (cosmos25) -> runs/r100/frames/<clip>.jpg; caption: r84.py with R84_OUT=runs/r100 R84_ANYFRAMES=1
  inputs (cosmos25) -> runs/r100/inputs_{Z100,Z100L}/<clip>, zones/<clip>.npz
  assemble (cosmos25) -> runs/r100/{Z100,Z100L}/<clip>__s<S>.npz (render-route clips; the rest = round-82 Z)"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
O = R / "runs/r100"


def clips():
    route = json.load(open(R / "runs/r82/route.json"))
    return {k: v for k, v in route.items() if v["kind"] == "remove" and v["route"] == "render"}


def meta(k):
    r, it = k.split("_", 1)
    return R / f"runs/r82/inputs_{r}_rm/{it}", R / f"runs/r82/zones_{r}/{it}.npz"


def capframes():
    (O / "frames").mkdir(parents=True, exist_ok=True)
    for k in clips():
        d, _ = meta(k)
        t_e = json.load(open(d / "meta.json"))["t_e"]
        g = np.load(R / "runs/r51/rose" / f"{k}__s42.npz")["gen"]
        Image.fromarray(g[min(t_e + 8, len(g) - 1)]).resize((960, 544)).save(O / "frames" / f"{k}.jpg", quality=95)
    print("frames", len(list((O / "frames").glob("*.jpg"))), flush=True)


def inputs():
    import r30_inputs as R30
    (O / "zones").mkdir(parents=True, exist_ok=True)
    for k in clips():
        d, zf = meta(k)
        g = np.load(R / "runs/r51/rose" / f"{k}__s42.npz")["gen"]
        v = np.stack([np.asarray(Image.fromarray(f).resize((960, 544), Image.BICUBIC)) for f in g])
        if not (O / "zones" / f"{k}.npz").exists():
            os.symlink(zf, O / "zones" / f"{k}.npz")
        for arm in ("Z100", "Z100L"):
            o = O / f"inputs_{arm}" / k
            if (o / "meta.json").exists():
                continue
            o.mkdir(parents=True, exist_ok=True)
            R30.write(o / "none.mp4", v)
            R30.write(o / "src.mp4", v)
            cap = O / "prompts" / f"{k}.txt"
            text = cap.read_text() if arm == "Z100" else (d / "prompt.txt").read_text()
            (o / "prompt.txt").write_text(text.strip() + "\n")
            m = json.load(open(d / "meta.json"))
            m["arm"] = f"r100 {arm}"
            json.dump(m, open(o / "meta.json", "w"))
        print(k, "inputs", flush=True)


def assemble():
    import r51_common as C51
    route = json.load(open(R / "runs/r82/route.json"))
    for arm in ("Z100", "Z100L"):
        (O / arm).mkdir(exist_ok=True)
        for k, v in route.items():
            if v["kind"] != "remove":
                continue
            for s in (42, 2, 3):
                dst = O / arm / f"{k}__s{s}.npz"
                if dst.exists():
                    continue
                if k in clips():
                    p = O / f"h3_{arm}" / f"{k}__f3_s{s}.npz"
                    if not p.exists():
                        print("missing", p, flush=True)
                        continue
                    C51.save(dst, np.load(p)["gen"], 96)
                else:
                    shutil.copy(R / "runs/r82/Z" / f"{k}__s{s}.npz", dst)
    print("assembled", flush=True)


if __name__ == "__main__":
    {"capframes": capframes, "inputs": inputs, "assemble": assemble}[sys.argv[1]]()
