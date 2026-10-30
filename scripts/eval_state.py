"""Round 23 (direction B): generate and score state-change edits (scripts/state_score.py) on data/pairs_state/* pairs.
Modes (one variable at a time):
  text    : zone held from t_e, per-pair action prompt
  generic : same zone, neutral prompt (control: does the text drive the event?)
  key     : text + the filmed last frame kept in the zone (mask off at frame 48): the end state is given, the event is generated
  prevent : direction reversed: input = filmed clip, target = held clip, prompt = nothing happens (undo the event)
Null modes (no GPU): hold target cut dissolve blur. Usage: eval_state.py NAME LORA|base|null OUT_JSON [--mode --dir --seed --save --shard --nsh]
VACE_MODEL selects the backbone. Resumes from OUT_JSON; writes atomically; saves the first --save clips."""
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
import state_score as SC  # noqa: E402

GENERIC = "A static camera films a table top. Nothing changes; the scene stays the same until the end of the video."
NULLS = ("hold", "target", "cut", "dissolve", "blur")


CROSS = {"place": ("Tearing something into pieces", "tears the paper into pieces"), "deform": ("Opening something", "opens the box"), "artic": ("Folding something", "folds the cloth")}


def cross_prompt(meta):
    lab, act = CROSS[meta["cls"]] if meta["cls"] in CROSS else CROSS["place"]
    return "A static camera films a table top. A hand " + act + ". The result stays that way until the end of the video; nothing else changes.", lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("lora")
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", default="text", choices=("text", "generic", "key", "prevent", "text_grey", "generic_grey", "key_grey", "prevent_grey", "keymid_grey", "keyt_grey", "keytg_grey", "keyt4g_grey", "keyt4_grey", "cross", "cross_grey") + NULLS)
    ap.add_argument("--dir", type=Path, default=R / "data/pairs_state/eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", type=int, default=12)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nsh", type=int, default=1)
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    files = sorted(a.dir.glob("pair_*.npz"))[a.shard:: a.nsh]
    if a.max:
        files = files[: a.max]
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
        d = SC.load_state_pair(f)
        te, S, T, R_, z2, meta = d["t_e"], d["source"], d["target"], d["insert_mask"], d["zone"], d["meta"]
        e1 = int(meta["e1"])
        z = np.zeros(S.shape[:3], bool)
        z[te:] = z2
        if a.lora == "null":
            g = SC.nulls(S, T, te, z2, e1)[a.mode]
        else:
            base_mode = a.mode.replace("_grey", "")
            kf = None
            L.PROMPT = GENERIC if base_mode in ("generic", "prevent", "keytg", "keyt4g") else meta.get("prompt", GENERIC)
            if base_mode == "cross":  # the prompt of another class on the same clip (does the text decide the event?)
                L.PROMPT, cross_label = cross_prompt(meta)
            cond = (S if base_mode != "prevent" else T).copy()
            if a.mode.endswith("_grey"):  # VACE's reactive stream shows the masked pixels: grey them so the source future is really hidden
                cond[te:][:, z2] = 127
            if base_mode == "key":
                kf = len(T) - 1
                cond[kf][z2] = T[kf][z2]
                z[kf] = False
            elif base_mode == "keymid":  # the filmed state right after the event is given; the rest must carry it to the end
                kf = min(e1 + 2, 40)
                cond[kf][z2] = T[kf][z2]
                z[kf] = False
            elif base_mode in ("keyt", "keytg"):  # the edit at t itself: the settled end state pasted into frame t, then generate on (the B form)
                kf = te
                cond[kf][z2] = np.median(T[-6:], axis=0).astype(np.uint8)[z2]
                z[kf] = False
            elif base_mode in ("keyt4", "keyt4g"):  # VACE samples the mask at frames 1, 5, ..13, 17..: hold the pasted state over frames 12-16 so the mask really turns off
                kf = te + 4
                Q = np.median(T[-6:], axis=0).astype(np.uint8)
                for k_ in range(te, te + 5):
                    cond[k_][z2] = Q[z2]
                    z[k_] = False
            g = L.gen_edit(pipe, cond, z, a.seed)
        A, B = (T, S) if a.mode.startswith("prevent") else (S, T)  # score: from A's state (0) to B's state (1)
        m = SC.score(g, A, B, te, R_, z2, e1)
        if m is None:
            continue
        Q_ = np.median(T[-6:], axis=0).astype(np.float32)
        m["dq"] = [round(float(np.abs(g[k_].astype(np.float32) - Q_).mean(-1)[R_].mean()), 1) for k_ in range(te, len(g))]  # distance to the end state over time
        m.update({"pair": f.stem, "name": a.name, "mode": a.mode, "seed": a.seed, "cls": meta["cls"], "label": meta["label"], "e1": e1, "cross_label": cross_prompt(meta)[1] if a.mode.startswith("cross") else None,
                  "kf": kf if a.lora != "null" else None})
        rows.append(m)
        if pipe is not None and (k % 10 == 0 or os.environ.get("SAVE_ALL")):
            sd = a.out.parent / "videos" / a.name
            sd.mkdir(parents=True, exist_ok=True)
            buf, off = SC.enc_video(g)
            np.savez(sd / f"{f.stem}.npz", gen=buf, off=off)
        print(f.stem, a.name, f"final {m['final']:.2f} copy {m['copy']} third {m['third']} trans {m['trans']:+.2f}", flush=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=0))
        os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
