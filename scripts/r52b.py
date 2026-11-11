"""Round 52b (OpenVE-Bench local_remove, the 20 round-52 videos): the removal fill swapped for a dedicated remover.
  remove  (cosmos25 + cv)  M: MiniMax-Remover on the 81-frame source (832x480, as its test script: 12 steps, mask dilation
                           iterations 6, seed 42) with the round-52 SAM 2 track of the removed object (runs/r52/tracks)
                           -> runs/r52/M/<vid>.npz (81 x 544 x 960)
  inputs  (cosmos25)       A2: H3 pins the first frames of M (the f3 feeding, t_e 8, as arm A pinned B) and generates the
                           rest from the same Qwen3-VL caption -> runs/r52/inputs_A2/<vid>
  collect (cosmos25)       runs/r52/h3_A2/<vid>__f3_s42.npz -> runs/r52/A2/<vid>.npz
H3 itself: r25_h3real19.py --inp runs/r52/inputs_A2 --out runs/r52/h3_A2 --arms f3 --seed 42 (pool_A2)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r52_common as C  # noqa: E402

IDX = np.round(np.arange(96) * 80 / 95).astype(int)
W, H = 832, 480


def rm_items():
    return {k: v for k, v in C.items().items() if v["cat"] == "local_remove"}


def remove():
    import torch
    from PIL import Image
    import r51_common as C51
    repo, wts = C.R / "third_party/MiniMax-Remover", C.R / "weights/minimax-remover"
    sys.path.insert(0, str(repo))
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel
    todo = [v for v in rm_items() if not (C.O / "M" / f"{v}.npz").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    pipe = Minimax_Remover_Pipeline(transformer=Transformer3DModel.from_pretrained(str(wts / "transformer"), torch_dtype=torch.float16),
                                    vae=AutoencoderKLWan.from_pretrained(str(wts / "vae"), torch_dtype=torch.float16),
                                    scheduler=UniPCMultistepScheduler.from_pretrained(str(wts / "scheduler"))).to("cuda")
    (C.O / "M").mkdir(exist_ok=True)
    for vid in todo:
        dst = C.O / "M" / f"{vid}.npz"
        tp = C.O / "tracks" / f"{vid}.npz"
        if dst.exists() or not tp.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        m = C51.unpack(np.load(tp)["mask"])
        src = C.src(vid)
        img = torch.from_numpy(np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.BICUBIC)) for f in src])).float() / 127.5 - 1.0
        msk = torch.from_numpy(np.stack([np.asarray(Image.fromarray(f.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
                                         for f in m])[..., None].astype(np.float32))
        out = pipe(images=img, masks=msk, num_frames=C.NF, height=H, width=W, num_inference_steps=12,
                   generator=torch.Generator("cuda").manual_seed(42), iterations=6).frames[0]
        C.save(dst, (np.asarray(out) * 255).round().clip(0, 255).astype(np.uint8))
        print(vid, "M", f"{time.time() - t0:.0f} s", flush=True)


def inputs():
    import r30_inputs as R30
    vl = json.load(open(C.O / "vlm.json"))
    for vid, v in rm_items().items():
        b = C.O / "M" / f"{vid}.npz"
        d = C.O / "inputs_A2" / vid
        if not b.exists() or (d / "meta.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        R30.write(d / "none.mp4", np.load(b)["gen"][IDX])
        R30.write(d / "src.mp4", C.src(vid)[IDX])
        (d / "prompt.txt").write_text(vl[vid]["caption"])
        json.dump({"pair": vid, "t_e": 8, "frames": 96, "arm": "r52b A2", "kind": v["cat"]}, open(d / "meta.json", "w"))
        print("inputs", vid, flush=True)


def collect():
    for vid in rm_items():
        p = C.O / "h3_A2" / f"{vid}__f3_s42.npz"
        dst = C.O / "A2" / f"{vid}.npz"
        if p.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            C.save(dst, np.load(p)["gen"][np.round(np.arange(C.NF) * 95 / (C.NF - 1)).astype(int)])
            print("collect", vid, flush=True)


if __name__ == "__main__":
    {"remove": remove, "inputs": inputs, "collect": collect}[sys.argv[1]]()
