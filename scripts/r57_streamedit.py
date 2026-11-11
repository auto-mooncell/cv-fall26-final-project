"""Round 57 baseline StreamEdit (DSL-Lab/StreamGVE, Self-Forcing_StreamEdit on Wan2.1-T2V-1.3B, training-free), run as its
inference_edit_streamedit.sh does, with the first-frame condition (the propagation use).
  prompts (cosmos25)  Qwen3-VL-32B writes StreamEdit's four text fields per edit, following the repo's own conventions
                      (README examples given as few-shot): src_prompt (the original video), trg_prompt (the same text
                      minimally changed), src_word / trg_word (removal: the object / a background phrase; addition: the
                      add location / the added object). Words must occur in their prompts, else a fixed fallback.
                      -> runs/r51/streamedit_prompts.json
  run     (cosmos25 + streamedit_pydeps, cwd = the repo)  the edit window starts at our edit frame 11: the source frames
                      11..95 (81 evenly spaced, 832x480) with first_frame_edit = our edited frame 11 (none[11]); frames
                      0..10 stay the source. fg_boost_factor 2 (the repo's first-frame setting), blend_power 2, 15 steps,
                      flow shift 1, EMA generator, seed per output. All 27 edits x 3 seeds.
-> runs/r51/streamedit/<id>__s<seed>.npz (r51_common.save). Copies split by claims."""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

REPO = C.R / "third_party/StreamGVE/Self-Forcing_StreamEdit"
PJ = C.O / "streamedit_prompts.json"
W, H, NF, TE = 832, 480, 81, 11

FEW = """Examples from the StreamEdit repository:
Colour change: src_prompt "A grey Mini Cooper is smoothly navigating a roundabout in a bustling urban area, surrounded by historic buildings and other vehicles. The camera remains stationary, capturing the car's movement through the roundabout." trg_prompt "A yellow Mini Cooper is smoothly navigating a roundabout in a bustling urban area, surrounded by historic buildings and other vehicles. The camera remains stationary, capturing the car's movement through the roundabout." src_word "A grey Mini Cooper" trg_word "A yellow Mini Cooper"
Removal: src_prompt "A cat is pouncing playfully on a toy in a cozy living room, with a sofa and a window in the background. The camera remains fixed, focusing on the cat's playful behavior." trg_prompt "A cat is pouncing playfully in a cozy living room, with a sofa and a window in the background. The camera remains fixed, focusing on the cat's playful behavior." src_word "a toy" trg_word "cozy living room"
Addition: src_prompt "A dog is wagging its tail excitedly while sitting on a sandy beach with waves crashing in the background. The camera remains fixed, focusing on the dog's joyful expression." trg_prompt "A dog wearing sunglasses is wagging its tail excitedly while sitting on a sandy beach with waves crashing in the background. The camera remains fixed, focusing on the dog's joyful expression." src_word "A dog" trg_word "wearing sunglasses"
Rules: for a removal, src_word is the removed object as written in src_prompt and trg_word is a background phrase written in trg_prompt. For an addition, src_word is the place where the object is added as written in src_prompt and trg_word is the added object as written in trg_prompt."""


def prompts():
    import r31_predict as P
    its = C.items()
    out = json.load(open(PJ)) if PJ.exists() else {}
    m = None
    for i, v in its.items():
        if i in out:
            continue
        if m is None:
            m = P.VLM("qwen3vl")
        s = C.src(v)
        ims = [Image.fromarray(s[k]).resize((640, 363)) for k in (0, 32, 64, 95)] + [Image.fromarray(C.none(v)[TE]).resize((640, 363))]
        ask = (f'The first 4 images are frames, in time order, of a 4-second video. The edit "{C.instruction(v)}" is applied '
               "(the last image is the edited frame). Write the text inputs of a text-driven video editor. " + FEW +
               '\nOutput only JSON: {"src_prompt": "...", "trg_prompt": "...", "src_word": "...", "trg_word": "..."}. '
               "src_prompt describes the original video in 2 sentences and at most 60 words (scene, objects, motion, "
               "camera); trg_prompt is the same text with only the edited object changed. src_word and trg_word are short "
               "phrases copied exactly from the prompts.")
        t = m.ask(ims, ask, max_new=700)
        print(i, "raw", t.replace("\n", " ")[:400], flush=True)
        g = re.search(r"\{.*\}", t, re.S)
        r = {}
        try:
            r = json.loads(g.group(0)) if g else {}
        except json.JSONDecodeError:
            pass
        ok = all(isinstance(r.get(k), str) and r[k] for k in ("src_prompt", "trg_prompt", "src_word", "trg_word")) and \
            r["src_word"].lower() in r["src_prompt"].lower() and r["trg_word"].lower() in r["trg_prompt"].lower()
        if not ok:                              # fallback from the item texts: the state line is the edited scene
            obj = re.sub(r"^(removed|added) ", "", v["words"].strip().rstrip("."))
            st = v["state"].strip()
            if v["kind"] == "remove":
                r = {"src_prompt": st.rstrip(".") + f", and {obj}.", "trg_prompt": st, "src_word": obj,
                     "trg_word": st.split(" films ", 1)[-1].split(",")[0].split(" with ")[0]}
            else:
                r = {"src_prompt": st, "trg_prompt": st.rstrip(".") + f", and {obj}.",
                     "src_word": st.split(" films ", 1)[-1].split(",")[0].split(" with ")[0], "trg_word": obj}
        r["vlm_ok"] = ok
        out[i] = r
        json.dump(out, open(PJ, "w"), indent=1)
        print(i, v["kind"], ok, "|", r["src_word"], "->", r["trg_word"], "|", r["trg_prompt"][:140], flush=True)


def sdpa_flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None, q_scale=None, causal=False,
                         window_size=(-1, -1), deterministic=False, dtype=None, version=None):
    """drop-in for wan.modules.attention.flash_attention (flash-attn 2 is not installed in this env): the same varlen
    semantics with torch SDPA. q [B, Lq, N, C], k / v [B, Lk, N, C]; keys at positions >= k_lens[b] are masked, queries
    at positions >= q_lens[b] give zeros (flash-attn varlen leaves them out)."""
    import torch
    import torch.nn.functional as F
    assert window_size == (-1, -1)
    b, lq, lk, out = q.size(0), q.size(1), k.size(1), q.dtype
    hd = (torch.float16, torch.bfloat16)
    q = q if q.dtype in hd else q.to(torch.bfloat16)
    k, v = k.to(q.dtype), v.to(q.dtype)
    if q_scale is not None:
        q = q * q_scale
    mask = None
    if k_lens is not None:
        mask = (torch.arange(lk, device=q.device)[None, :] < k_lens.to(q.device)[:, None])[:, None, None, :]
    x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                       dropout_p=dropout_p, is_causal=causal and mask is None, scale=softmax_scale)
    x = x.transpose(1, 2)
    if q_lens is not None:
        x = x * (torch.arange(lq, device=q.device)[None, :] < q_lens.to(q.device)[:, None])[:, :, None, None]
    return x.type(out)


def run():
    import torch
    from argparse import Namespace
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    import wan.modules.attention as WA
    import wan.modules.model as WM
    if not WA.FLASH_ATTN_2_AVAILABLE and not WA.FLASH_ATTN_3_AVAILABLE:
        WA.flash_attention = WM.flash_attention = sdpa_flash_attention
        print("flash-attn missing: SDPA drop-in for wan flash_attention", flush=True)
    from torchvision import transforms
    from inference_edit_streamedit import load_pipe
    from utils.misc import set_seed
    pr = json.load(open(PJ))
    d, todo, its = C.todo("streamedit")
    todo = [(i, s) for i, s in todo if i in pr]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    a = Namespace(config_path="configs/self_forcing_dmd.yaml", checkpoint_path="checkpoints/self_forcing_dmd.pt", use_ema=True,
                  step=15, flow_shift=1.0, sink_size=0, seed=0)
    pipe, low_memory, device, _ = load_pipe(a)
    tf = transforms.Compose([transforms.Resize((H, W)), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    for i, s in todo:
        dst = d / f"{i}__s{s}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        t0 = time.time()
        v, p = its[i], pr[i]
        src = C.src(v)
        idx = np.round(np.linspace(TE, 95, NF)).astype(int)
        fr = [Image.fromarray(src[k]) for k in idx]
        ed = Image.fromarray(C.none(v)[TE])
        set_seed(s)
        with torch.no_grad():
            lat = pipe.vae.encode_to_latent(torch.stack([tf(f) for f in fr], 1).unsqueeze(0).to(device, torch.bfloat16)).to(device, torch.bfloat16)
            enc = lambda im: pipe.vae.encode_to_latent(tf(im).unsqueeze(0).unsqueeze(2).to(lat)).to(lat)  # noqa: E731
            s0, e0 = enc(fr[0]), enc(ed)
            pipe.vae.model.clear_cache()
            out = pipe.rollout_inference(src_video=lat, src_prompts=p["src_prompt"], trg_prompts=p["trg_prompt"],
                                         src_trigger_words=p["src_word"], trg_trigger_words=p["trg_word"], return_latents=False,
                                         wo_video_decode=False, profile=False, low_memory=low_memory,
                                         independent_first_frame=True, triple_first_frame=False, src_initial_latent=s0,
                                         trg_initial_latent=e0, fg_boost_factor=2.0, blend_power=2.0,
                                         rollout_chunk_size=21, rollout_overlap_block_num=1)
            pipe.vae.model.clear_cache()
        g = (out[0].permute(0, 2, 3, 1).float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        # back on the 96-frame clock: 0..10 source, 11..95 the edit (nearest of the 81 outputs)
        pre = np.stack([np.asarray(Image.fromarray(src[k]).resize((g.shape[2], g.shape[1]), Image.BICUBIC)) for k in range(TE)])
        post = g[np.clip(np.round((np.arange(TE, 96) - TE) * (len(g) - 1) / (95 - TE)).astype(int), 0, len(g) - 1)]
        C.save(dst, np.concatenate([pre, post]), len(g))
        print(i, s, "streamedit", g.shape, p["src_word"], "->", p["trg_word"], f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    {"prompts": prompts, "run": run}[sys.argv[1]]()
