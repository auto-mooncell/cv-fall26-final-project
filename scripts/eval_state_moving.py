"""Round 23 B6: the end state pasted into frames t..t+4 of a MOVING-camera clip, then generated on with the zone following the camera.
Every output is warped to the camera of t_e and scored with state_score.score on the fixed state region, so persistence means the state
stays on the object while the camera moves.
Arms: gen (VACE, zone grey after the pasted frames, stay-the-same prompt), nulls hold, fixed (end state pasted at fixed image coordinates:
what a static paste does), warped (end state warped by the homography: the strong classical baseline), target.
Usage: eval_state_moving.py NAME LORA|base|null OUT_JSON [--mode gen|hold|fixed|warped|target --dir --seed]. VACE_MODEL selects the backbone."""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path("/path/to/project")
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import eval_ladder as L  # noqa: E402
import state_score as SC  # noqa: E402
from eval_state import GENERIC  # noqa: E402

W, H = 480, 272


def jpg(b):
    return cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def to_frame(im, h, nearest=False):
    """stabilised (camera of t_e) -> frame k."""
    return cv2.warpPerspective(im, np.linalg.inv(h), (W, H), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def to_ref(V, Hs):
    return np.stack([cv2.warpPerspective(v, h, (W, H)) for v, h in zip(V, Hs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("lora")
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", default="gen", choices=("gen", "hold", "fixed", "warped", "target"))
    ap.add_argument("--dir", type=Path, default=R / "data/pairs_state/moving")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    files = sorted(a.dir.glob("pair_*.npz"))
    rows = json.loads(a.out.read_text()) if a.out.exists() else []
    done = {r["pair"] for r in rows}
    todo = [(k, f) for k, f in enumerate(files) if f.stem not in done]
    print(f"{a.name}: {len(done)} rows, {len(todo)} to do", flush=True)
    pipe = None
    if a.lora != "null" and todo:
        from diffusers import WanVACEPipeline
        pipe = WanVACEPipeline.from_pretrained(R / "weights" / os.environ.get("VACE_MODEL", "Wan2.1-VACE-1.3B-diffusers"), torch_dtype=torch.bfloat16).to("cuda")
        if a.lora != "base":
            pipe.load_lora_weights(a.lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
            pipe.set_adapters(["x"], [1.0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for k, f in todo:
        d = np.load(f)
        T = SC.dec_video(d["tgt"], d["off"])
        te, z, state, Hs = int(d["t_e"]), d["zone"], d["insert_mask"], d["H"]
        meta = json.loads(bytes(d["meta"]).decode())
        e1, n = int(meta["e1"]), len(T)
        Pl, Q = jpg(d["plate"]), jpg(d["endst"])
        zk = np.stack([to_frame(z.astype(np.uint8) * 255, Hs[t], True) > 127 for t in range(n)])
        zk[:te] = False
        S = T.copy()
        for t in range(te, n):
            S[t][zk[t]] = to_frame(Pl, Hs[t])[zk[t]]
        if a.mode == "gen":
            cond = S.copy()
            mask = zk.copy()
            for t in range(te, n):
                if t <= te + 4:
                    cond[t][zk[t]] = to_frame(Q, Hs[t])[zk[t]]
                    mask[t] = False
                else:
                    cond[t][zk[t]] = 127
            L.PROMPT = GENERIC.replace("A static camera films a table top", "A hand-held camera films a scene")
            g = L.gen_edit(pipe, cond, mask, a.seed)
        elif a.mode == "hold":
            g = S
        elif a.mode == "target":
            g = T
        else:
            g = S.copy()
            for t in range(te, n):
                if a.mode == "warped":
                    g[t][zk[t]] = to_frame(Q, Hs[t])[zk[t]]
                else:
                    g[t][zk[te]] = Q[zk[te]]  # fixed: pasted at the image coordinates of t_e, ignores the camera
        m = SC.score(to_ref(g, Hs), to_ref(S, Hs), to_ref(T, Hs), te, state, z, e1)
        if m is None:
            continue
        m["dq"] = [round(float(np.abs(cv2.warpPerspective(g[t], Hs[t], (W, H)).astype(np.float32) - Q.astype(np.float32)).mean(-1)[state].mean()), 1) for t in range(te, n)]
        m.update({"pair": f.stem, "name": a.name, "mode": a.mode, "seed": a.seed, "cls": meta["cls"], "label": meta["label"], "e1": e1, "move_px": meta.get("move_px")})
        rows.append(m)
        if pipe is not None and (k % 10 == 0 or os.environ.get("SAVE_ALL")):
            sd = a.out.parent / "videos" / a.name
            sd.mkdir(parents=True, exist_ok=True)
            buf, off = SC.enc_video(g)
            np.savez(sd / f"{f.stem}.npz", gen=buf, off=off)
        print(f.stem, a.name, f"final {m['final']:.2f} third {m['third']}", flush=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=0))
        os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
