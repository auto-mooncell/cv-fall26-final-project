"""Round 34 V: V-JEPA 2 (ViT-L fpc64-256, MIT) surprise as a plausibility score for 96-frame 24 fps clips.
Clip -> 48 frames (every 2nd, 12 fps), each squashed to 256x256, ImageNet-normalised.
Sliding windows: context = 16 frames, target = the next 8 frames, stride 4 frames.
- The context is encoded alone (no look-ahead).
- The predictor predicts the target tokens from the context tokens.
- The target is the encoder output of the whole window at the target positions.
- Window surprise = mean L1 between layer-normed prediction and target.
- Clip score: mean over windows (pre-registered); max also stored.
Tests:
  (i) real future vs H3 f3 continuation, round-28 A items, seeds 42 / 2 (pair: real should be less surprising)
  (ii) round-29 O (outcome prompt, ✓ by my read) vs round-28 neutral f3 (✗), same item and seed, 6 items x 2 seeds
Out runs/r34/vjepa.json (per clip scores and pair results)."""
import json
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F

R = Path("/path/to/project")
MP = next(Path("/path/to/.huggingface/hub/models--facebook--vjepa2-vitl-fpc64-256/snapshots").iterdir())
OK6 = ["A_ball_train", "A_ball_block_fall", "A_duck_box_fall", "A_stack_release", "B_cup_duck", "B_cup_train"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_mp4(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def prep(v):
    v = v[:96:2]  # 48 frames, 12 fps
    x = torch.from_numpy(v).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD)  # T,3,256,256


@torch.no_grad()
def surprise(model, x, C=16, Fw=8, step=4):
    per_t = 256  # 16 x 16 patches per tubelet
    out = []
    for s in range(0, x.shape[0] - C - Fw + 1, step):
        ctx = x[s:s + C][None].cuda().to(torch.bfloat16)
        win = x[s:s + C + Fw][None].cuda().to(torch.bfloat16)
        h_ctx = model.encoder(pixel_values_videos=ctx).last_hidden_state  # 1, C/2*256, D
        h_win = model.encoder(pixel_values_videos=win).last_hidden_state
        nc, nt = (C // 2) * per_t, (Fw // 2) * per_t
        cm = [torch.arange(nc, device="cuda")[None]]
        tm = [torch.arange(nc, nc + nt, device="cuda")[None]]
        pred = model.predictor(encoder_hidden_states=h_ctx, context_mask=cm, target_mask=tm).last_hidden_state
        tgt = h_win[:, nc:nc + nt]
        d = (F.layer_norm(pred.float(), pred.shape[-1:]) - F.layer_norm(tgt.float(), tgt.shape[-1:])).abs().mean()
        out.append(float(d))
    return out


def main():
    from transformers import VJEPA2Model
    model = VJEPA2Model.from_pretrained(MP, dtype=torch.bfloat16).cuda().eval()
    res = {"clips": {}, "pairs_i": [], "pairs_ii": []}

    def score(key, v):
        if key not in res["clips"]:
            s = surprise(model, prep(v))
            res["clips"][key] = {"mean": float(np.mean(s)), "max": float(np.max(s)), "win": s, "frames": int(len(v))}
            print(key, res["clips"][key]["mean"], flush=True)
        return res["clips"][key]["mean"]

    for d in sorted((R / "runs/r28/inputs").iterdir()):
        if not d.name.startswith("A_"):
            continue
        real = load_mp4(d / "src.mp4")
        if len(real) < 96:
            print("skip short real", d.name, len(real))
            continue
        sr = score(f"real/{d.name}", real)
        for s in (42, 2):
            f = R / "runs/r28/h3" / f"{d.name}__f3_s{s}.npz"
            if f.exists():
                sg = score(f"r28/{d.name}_s{s}", np.load(f)["gen"])
                res["pairs_i"].append([d.name, s, sr, sg, sr < sg])
    for n in OK6:
        for s in (42, 2):
            fo, fn = R / "runs/r29/h3_out" / f"{n}__f3_s{s}.npz", R / "runs/r28/h3" / f"{n}__f3_s{s}.npz"
            if fo.exists() and fn.exists():
                so = score(f"r29O/{n}_s{s}", np.load(fo)["gen"])
                sn = score(f"r28/{n}_s{s}", np.load(fn)["gen"])
                res["pairs_ii"].append([n, s, so, sn, so < sn])
    for k in ("pairs_i", "pairs_ii"):
        p = res[k]
        print(k, f"{sum(x[-1] for x in p)}/{len(p)} pairs prefer the real / ✓ clip", flush=True)
    json.dump(res, open(R / "runs/r34/vjepa.json", "w"), indent=1)
    print("vjepa done")


if __name__ == "__main__":
    main()
