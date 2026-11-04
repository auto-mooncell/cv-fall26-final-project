"""Round 25b: MiniMax-H3 (33B, zero-shot) continuation on the 19 real-clip insertions of rounds 3-20
(runs/e2e_real_inputs_pf3/<pair>/none.mp4: 960x544, 24 fps, 96 frames, the shaded primitive pasted from t_e on),
so section 1 of the comparison page gets an H3 column. Same procedure as the round-24 "hist" arm (scripts/r24_h3.py):
pinned = the real prefix [0, t_e) + frame t_e (with the insertion), held to the end of its latent group; the rest
generated, full frame, no zone. Prompt = clip scene text (round 24) + one sentence naming the inserted object + the
round-24 TAIL; never states the outcome.
Out: runs/r25/h3real19/<pair>__hist_s42.npz (gen: 96 x 360 x 640 x 3 uint8, t_e, pinned_frames); prompts in
runs/r25/h3real19/prompts/<pair>.pt. Claims as r24_h3 (several workers may share the list).
Usage (venv sgr_vdn_h3): r25_h3real19.py [--shard i/n] [--seed 42] [--steps 50] [--prompts-only]"""
import argparse
import json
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


def encode(texts):
    sys.path.insert(0, "/path/to/project/scripts")
    import r24_prompts as RP
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration
    (OUT / "prompts").mkdir(parents=True, exist_ok=True)
    todo = {k: v for k, v in texts.items() if not (OUT / "prompts" / f"{k}.pt").exists()}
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
                    "text": text}, OUT / "prompts" / f"{k}.pt")
        print("prompt", k, len(ids), text, flush=True)
    del te
    torch.cuda.empty_cache()


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--prompts-only", action="store_true")
    a = ap.parse_args()
    import r24_prompts as RP
    RH.TAIL = RP.TAIL
    pairs = sorted(d.name for d in INP.iterdir() if (d / "none.mp4").exists())
    OUT.mkdir(parents=True, exist_ok=True)
    encode(prompts(pairs))
    if a.prompts_only:
        return
    i, n = map(int, a.shard.split("/"))
    js = [p for k, p in enumerate(pairs) if k % n == i and not (OUT / f"{p}__hist_s{a.seed}.npz").exists()]
    print("todo", len(js), flush=True)
    if not js:
        return
    dev = "cuda"
    tr = RH.MiniMaxH3Transformer3DModel.from_pretrained(H.BASE, subfolder="transformer", torch_dtype=torch.bfloat16).to(dev).eval()
    vae = RH.AutoencoderKLMiniMaxH3.from_pretrained(H.UP, subfolder="vae").to(dev).eval()
    for p in js:
        dst = OUT / f"{p}__hist_s{a.seed}.npz"
        if dst.exists() or not RH.claim(dst):
            continue
        none = read(INP / p / "none.mp4")
        t_e = json.load(open(INP / p / "meta.json"))["t_e"]
        T = len(none)
        pr = torch.load(OUT / "prompts" / f"{p}.pt", map_location="cpu", weights_only=False)
        emb, tags = pr["prompt_embeds"].to(dev, torch.bfloat16), pr["text_token_tags"]
        groups = H.latent_frames_of(RH.align_num_frames(T, 17, 5))
        hold = max(next(gr for gr in groups if t_e in gr)) + 1
        cond = np.concatenate([none[:t_e], np.repeat(none[t_e:t_e + 1], T - t_e, 0)])
        t0 = time.time()
        out = RH.run(tr, vae, emb, tags, cond, hold, a.steps, a.seed, dev)
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", gen=out, t_e=t_e, pinned_frames=hold)
        Path(str(dst)[:-4] + ".tmp.npz").rename(dst)
        print(p, f"T {T} t_e {t_e} pinned {hold}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
