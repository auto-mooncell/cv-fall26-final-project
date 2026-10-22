"""Why did end-to-end SFT (v0-v3, VACE-1.3B LoRA) fail? Probes that need no new training (2026-10-21).

P1  VAE / resolution ceiling. Encode -> decode the TARGET videos through the Wan VAE at the training resolution
    (480x272, 49 frames) and score the reconstruction like a generated video: inside the consequence region R
    (pixels where target differs from the no-consequence input `cond`, frames >= t_e) is it closer to the target
    than to cond? If even the reconstruction cannot express the consequence, end-to-end at this resolution is capped.
    Also reports how many latent cells R covers (8x8 spatial, 4x temporal compression).
P2  Does the model prefer the counterfactual at all? Flow-matching loss of the TARGET vs of the COPY (x0 = cond, the
    "nothing reacts" video), same context, same noise, same sigmas, restricted to the latent cells of R:
    pref = (L_copy - L_target) / (L_copy + L_target)  in [-1, 1];  > 0 = the model assigns the consequence
    higher likelihood than copying. Evaluated for zero-shot and every saved LoRA checkpoint (learning curves
    without sampling noise), on seen kinds and the held-out stroke kind.
P3  Loss allocation: share of the per-sample training loss that comes from R latents vs the rest of the zone vs
    outside it (how much of the gradient is about the consequence at all).
P4  Copy shortcut: P2 again with the source future hidden inside the zone (zone pixels after t_e + 2 set to grey,
    as `zblank`): if pref collapses, the model relies on the source future in the reactive stream.
Writes runs/diag_e2e/{p1,p2,p3}.json and prints tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/path/to/project")
sys.path.insert(0, str(ROOT / "src"))
from train_vace_lora import PROMPT, frame_mask, to_video_tensor  # noqa: E402
from zone import zone_mask  # noqa: E402

OUT = ROOT / "runs/diag_e2e"
SIGMAS = (0.2, 0.4, 0.6, 0.8)


def region(cond, target, t_e, thr=30):
    r = (np.abs(target.astype(np.int16) - cond.astype(np.int16)).max(-1) > thr).astype(np.uint8)
    r[:t_e] = 0
    return np.stack([cv2.dilate(f, np.ones((5, 5), np.uint8)) for f in r]).astype(bool)


def latent_mask(r, lt, lh, lw):
    """Pixel region (T,H,W) -> latent cells (lt,lh,lw): frame 0 -> latent 0, frames 4k-3..4k -> latent k."""
    T, H, W = r.shape
    out = np.zeros((lt, lh, lw), bool)
    for k in range(lt):
        fr = [0] if k == 0 else list(range(4 * k - 3, min(4 * k + 1, T)))
        m = r[fr].any(0)
        out[k] = cv2.resize(m.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_AREA) > 0
    return out


def scores(gen, cond, target, r):
    g, c, t = (x.astype(np.float32) for x in (gen, cond, target))
    if r.sum() < 50:
        return None
    d_tgt, d_cond = float(np.abs(g - t)[r].mean()), float(np.abs(g - c)[r].mean())
    return {"win": d_tgt < d_cond, "rel": (d_cond - d_tgt) / max(d_cond + d_tgt, 1e-6)}


class Probe:
    def __init__(self):
        from diffusers import WanVACEPipeline
        self.dev, self.dt = "cuda", torch.bfloat16
        model = Path(sys.argv[sys.argv.index("--model") + 1]) if "--model" in sys.argv else ROOT / "weights/Wan2.1-VACE-1.3B-diffusers"
        self.pipe = WanVACEPipeline.from_pretrained(model, torch_dtype=self.dt).to(self.dev)
        with torch.no_grad():
            self.pe, _ = self.pipe.encode_prompt(PROMPT, negative_prompt="", do_classifier_free_guidance=True, device=self.dev)
        self.pipe.text_encoder.to("cpu")
        vae = self.pipe.vae
        self.mean = torch.tensor(vae.config.latents_mean, device=self.dev).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(vae.config.latents_std, device=self.dev).view(1, -1, 1, 1, 1)
        self.scale = torch.ones(len(self.pipe.transformer.config.vace_layers), device=self.dev, dtype=self.dt)

    @torch.no_grad()
    def latent(self, video):
        x = self.pipe.vae.encode(to_video_tensor(video, self.dev, self.dt).to(self.pipe.vae.dtype)).latent_dist.mode()
        return (x.float() - self.mean) / self.std

    @torch.no_grad()
    def decode(self, z):
        x = self.pipe.vae.decode((z * self.std + self.mean).to(self.pipe.vae.dtype)).sample  # 1 C T H W in [-1, 1]
        return ((x[0].permute(1, 2, 3, 0).float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()

    @torch.no_grad()
    def ctx(self, cond, mask_np):
        cv = to_video_tensor(cond, self.dev, self.dt)
        m = torch.from_numpy(mask_np).to(device=self.dev, dtype=self.dt)[None, None]
        c = self.pipe.prepare_video_latents(cv, m, [[]], None, self.dev)
        return torch.cat([c, self.pipe.prepare_masks(m, [[]], None)], dim=1).to(self.dt)

    @torch.no_grad()
    def losses(self, ctx, x0, eps, sigma):
        xt = ((1 - sigma) * x0 + sigma * eps).to(self.dt)
        with torch.autocast("cuda", dtype=self.dt):
            pred = self.pipe.transformer(hidden_states=xt, timestep=torch.tensor([sigma * 1000], device=self.dev),
                                         encoder_hidden_states=self.pe, control_hidden_states=ctx,
                                         control_hidden_states_scale=self.scale, return_dict=False)[0]
        return ((pred.float() - (eps - x0)) ** 2).mean(1)[0]  # (lt, lh, lw) per-cell loss

    def set_lora(self, path, scale=1.0):
        try:
            self.pipe.unload_lora_weights()
        except Exception:  # noqa: BLE001
            pass
        if path is not None:
            self.pipe.load_lora_weights(path, weight_name="pytorch_lora_weights.safetensors", adapter_name="x")
            self.pipe.set_adapters(["x"], adapter_weights=[scale])


def pairs(split, n):
    for f in sorted(split.glob("pair_*.npz"))[:n]:
        d = np.load(f, allow_pickle=True)
        yield f.stem, d["cond"], d["target"], d["source"], int(d["t_e"]), json.loads(bytes(d["meta"]).decode())["kind"]


def pcve_cases():
    import eval_pcve_paste as EP
    man = json.loads((EP.EVAL / "benchmark_manifest.json").read_text())
    for e in [x for x in man["edits"] if x["edit_kind"] == "ADD"]:
        src, tgt = EP.read(EP.EVAL / e["source_video"]), EP.read(EP.EVAL / e["edited_video"])
        t_e = int(e.get("applies_from_frame") or 0)
        paste, _ = EP.build_paste(src, tgt, t_e)
        cond, ts = EP.down(paste, t_e)
        target, _ = EP.down(tgt, t_e)
        source, _ = EP.down(src, t_e)
        yield e["case_id"], cond, target, source, ts, "pcve_" + e["scene"]


def main():
    """Default: P1-P4 on zero-shot and v1-v3 checkpoints. `diag_e2e.py --only NAME=PATH:MODE ... [--out DIR]`:
    P2 / P4 only, for the given checkpoints (MODE full|zone), plus v2_s4000 as the reference."""
    global OUT
    only = None
    if "--only" in sys.argv:
        i = sys.argv.index("--only")
        only = [x for x in sys.argv[i + 1:] if not x.startswith("--") and "=" in x]
        only = [(x.split("=", 1)[0], Path(x.split("=", 1)[1].rsplit(":", 1)[0]), x.rsplit(":", 1)[1]) for x in only if "=" in x]
    if "--out" in sys.argv:
        OUT = Path(sys.argv[sys.argv.index("--out") + 1])
    OUT.mkdir(parents=True, exist_ok=True)
    P = Probe()
    if "--sets" in sys.argv:  # name=dir:n,name=dir:n (round 10: matched normal / slow speed sets)
        spec = sys.argv[sys.argv.index("--sets") + 1].split(",")
        sets = {x.split("=")[0]: list(pairs(ROOT / x.split("=")[1].split(":")[0], int(x.split(":")[1]))) for x in spec}
    else:
        sets = {"v3_val": list(pairs(ROOT / "data/pairs_v3/val", 24)), "v3_stroke": list(pairs(ROOT / "data/pairs_v3/test_stroke", 16)),
                "pcve_add": list(pcve_cases())}
    # ---------------- P1: VAE ceiling ----------------
    p1 = []
    for sname, items in (sets.items() if only is None else []):
        for pid, cond, target, source, t_e, kind in items:
            r = region(cond, target, t_e)
            z = P.latent(target)
            rec = P.decode(z)[: len(target)]
            s = scores(rec, cond, target, r)
            lm = latent_mask(r, z.shape[2], z.shape[3], z.shape[4])
            if s:
                p1.append({"set": sname, "pair": pid, **s, "region_px_per_frame": float(r[t_e:].sum() / max(len(r) - t_e, 1)),
                           "latent_cells": int(lm.sum()), "latent_cells_per_frame": float(lm[1:].sum() / max(lm.shape[0] - 1, 1))})
    (OUT / "p1.json").write_text(json.dumps(p1, indent=1))
    print("== P1 VAE reconstruction of the target (480x272): does it keep the consequence?")
    for sname in sets:
        s = [x for x in p1 if x["set"] == sname]
        if s:
            print(f"{sname:10s} n={len(s)} win {np.mean([x['win'] for x in s]):.2f} rel {np.mean([x['rel'] for x in s]):+.2f} | "
                  f"consequence region {np.median([x['region_px_per_frame'] for x in s]):.0f} px/frame = "
                  f"{np.median([x['latent_cells_per_frame'] for x in s]):.1f} latent cells per latent frame (median)", flush=True)
    # ---------------- P2/P3/P4 ----------------
    models = [("zero_shot", None, "full"), ("zero_shot_zone", None, "zone")]
    for v, mode in (("v1", "full"), ("v2", "zone"), ("v3", "zone")):
        for st in (1000, 2000, 3000, 4000):
            p = ROOT / f"runs/sft/{v}/lora_step{st}"
            if p.exists():
                models.append((f"{v}_s{st}", p, mode))
    if only is not None:
        models = [("v2_s4000", ROOT / "runs/sft/v2/lora_step4000", "zone")] + only
    if "--zero-shot-only" in sys.argv:  # capacity probe of another base model (no LoRA)
        models = [("zero_shot", None, "full"), ("zero_shot_zone", None, "zone")]
    p2, p3 = [], []
    cache = {}  # (set, pair, mode) -> latents / masks / contexts; independent of the LoRA
    for sname, items in sets.items():
        for pid, cond, target, source, t_e, kind in items:
            r = region(cond, target, t_e)
            if r.sum() < 50:
                continue
            x_t, x_c = P.latent(target), P.latent(cond)
            lm = torch.from_numpy(latent_mask(r, x_t.shape[2], x_t.shape[3], x_t.shape[4])).to(P.dev)
            for mode in ("full", "zone"):
                m = frame_mask(mode, source, cond, t_e)
                zm = torch.from_numpy(latent_mask(m, x_t.shape[2], x_t.shape[3], x_t.shape[4])).to(P.dev)
                ent = {"x_t": x_t, "x_c": x_c, "lm": lm, "zm": zm, "ctx": P.ctx(cond, m)}
                if mode == "zone":
                    cb = cond.copy(); hide = m.copy(); hide[: min(t_e + 2, len(m))] = False; cb[hide] = 127
                    ent["ctx_b"] = P.ctx(cb, m)
                cache[(sname, pid, mode)] = ent
    print("cached", len(cache), flush=True)
    for name, path, mode in models:
        P.set_lora(path)
        g = torch.Generator("cuda").manual_seed(0)
        for sname, items in sets.items():
            for pid, cond, target, source, t_e, kind in items:
                if (sname, pid, mode) not in cache:
                    continue
                c = cache[(sname, pid, mode)]
                ctx, x_t, x_c, lm, zm = c["ctx"], c["x_t"], c["x_c"], c["lm"], c["zm"]
                lt_, lc_ = [], []
                for sg in SIGMAS:
                    eps = torch.randn(x_t.shape, generator=g, device=P.dev)
                    Lt, Lc = P.losses(ctx, x_t, eps, sg), P.losses(ctx, x_c, eps, sg)
                    lt_.append(float(Lt[lm].mean())); lc_.append(float(Lc[lm].mean()))
                    if name in ("zero_shot_zone", "v2_s4000") and sg == 0.6:
                        tot = float(Lt.sum())
                        p3.append({"model": name, "set": sname, "pair": pid, "share_region": float(Lt[lm].sum()) / tot,
                                   "share_zone_rest": float(Lt[zm & ~lm].sum()) / tot, "share_outside": float(Lt[~zm & ~lm].sum()) / tot,
                                   "region_cells_frac": float(lm.float().mean())})
                Lt_m, Lc_m = np.mean(lt_), np.mean(lc_)
                row = {"model": name, "set": sname, "pair": pid, "kind": kind, "L_target": Lt_m, "L_copy": Lc_m,
                       "pref": (Lc_m - Lt_m) / max(Lc_m + Lt_m, 1e-9)}
                if mode == "zone" and (name in ("zero_shot_zone", "v2_s4000", "v3_s4000") or (only and name.endswith("s4000")) or "--p4-all" in sys.argv):  # P4
                    ctx_b = c["ctx_b"]
                    lt_b, lc_b = [], []
                    for sg in SIGMAS:
                        eps = torch.randn(x_t.shape, generator=g, device=P.dev)
                        lt_b.append(float(P.losses(ctx_b, x_t, eps, sg)[lm].mean())); lc_b.append(float(P.losses(ctx_b, x_c, eps, sg)[lm].mean()))
                    row["pref_hidden_future"] = (np.mean(lc_b) - np.mean(lt_b)) / max(np.mean(lc_b) + np.mean(lt_b), 1e-9)
                p2.append(row)
        print(f"done {name}", flush=True)
    (OUT / "p2.json").write_text(json.dumps(p2, indent=1))
    (OUT / "p3.json").write_text(json.dumps(p3, indent=1))
    print("== P2 preference for the counterfactual over copying (consequence latents; > 0 = prefers the consequence)")
    for name, _, _ in models:
        line = f"{name:15s}"
        for sname in sets:
            s = [x for x in p2 if x["model"] == name and x["set"] == sname]
            if s:
                line += f" | {sname} pref {np.mean([x['pref'] for x in s]):+.3f} (>0: {np.mean([x['pref'] > 0 for x in s]):.2f})"
        print(line, flush=True)
    print("== P4 same, source future hidden inside the zone")
    for name in [m[0] for m in models if m[0] in ("zero_shot_zone", "v3_s4000") or m[0].endswith("s4000") or "--p4-all" in sys.argv]:
        line = f"{name:15s}"
        for sname in sets:
            s = [x for x in p2 if x["model"] == name and x["set"] == sname and "pref_hidden_future" in x]
            if s:
                line += f" | {sname} pref {np.mean([x['pref'] for x in s]):+.3f} -> hidden {np.mean([x['pref_hidden_future'] for x in s]):+.3f}"
        print(line, flush=True)
    print("== P3 share of the training loss (sigma 0.6) by region")
    for name in ("zero_shot_zone", "v2_s4000"):
        for sname in sets:
            s = [x for x in p3 if x["model"] == name and x["set"] == sname]
            if s:
                print(f"{name:15s} {sname:10s} consequence cells {np.mean([x['region_cells_frac'] for x in s]):.3f} of latents, "
                      f"loss share: consequence {np.mean([x['share_region'] for x in s]):.3f}, rest of zone "
                      f"{np.mean([x['share_zone_rest'] for x in s]):.3f}, outside {np.mean([x['share_outside'] for x in s]):.3f}", flush=True)


if __name__ == "__main__":
    main()
