"""Learned counterfactual track predictor (track space, appearance-free).

Tokens: one per source object (its whole source track relative to its position at t_e, visibility, an
"after t_e" flag, absolute position at t_e, pixel radius), one per intervention disc (x, y, r, static) and a
learned INS token. A transformer (no positional order over objects, so it is permutation-equivariant)
mixes them; each object head outputs a residual track added to its source track (so "change nothing" is the
default) and the INS head outputs the inserted object's track relative to its centre (zero if static).
Coordinates are divided by the image width. Trained with L1 on frames >= t_e on data/tracks_v1
(src/gen_track_pairs.py) with tracker-like noise, dropped frames, radius jitter and horizontal flips.

  python src/track_model.py train --data data/tracks_v1 --out runs/track_model/v1
`load(ckpt)` / `predict(model, inputs, t_e, T, W, H)` are used by scripts/eval_tracks.py on PCVE inputs.
Hybrid (round 2, D): --hybrid adds the explicit image-plane physics prediction (src/track_physics2d.py) to every
object token, relative to its source position at t_e; it is precomputed for training data
(scripts/precompute_physics2d.py, <split>_phys dirs) and computed on the fly in `predict`.
Physics residual (round 4, D4r): --residual uses the same physics channel as input and, for samples with a STATIC
intervention, anchors the object heads on the physics prediction instead of the source track (output = physics +
learned correction, correction initialised at zero), so contact reactions start from explicit physics and the network
learns where physics is wrong. Dynamic insertions keep the source anchor.
Contact head (round 4, D4k): --contact-head adds an auxiliary per-object, per-frame logit "this object touches the
intervention in 3D" (PyBullet contact labels, data field `contact`), trained with weighted BCE next to the track loss;
it does not change the predicted tracks directly.
Relative geometry (round 4, D4g): --geom adds, per object and frame, the signed gap between the object's source
position and the nearest intervention disc (centre distance - r_obj - r_disc, px/100, clipped to [-1, 2]) and the
unit normal from that disc, plus the clipped closest approach after t_e -- the contact-relevant geometry that
centroid tracks + disc tokens only give implicitly (GNS / FIGNet-style relative features).
Operations (round 3): --ops adds 4 inputs per object token -- deleted flag, forced flag and the force arrow
(image-space velocity change at t_e in px/frame, /12.8) -- so one model covers add (disc tokens), delete and force.
Diagnostics: --oracle-params adds a token with the sample's true physical parameters (and per-object masses on
the object tokens); --extra-train adds training shards; neither is usable on real video.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 96
W_REF = 1280.0


def interp_fill(uv: np.ndarray) -> np.ndarray:
    """(..., T, 2) with NaN -> linearly filled along time (ends held); all-NaN rows -> 0."""
    out = uv.copy()
    flat = out.reshape(-1, uv.shape[-2], 2)
    idx = np.arange(uv.shape[-2])
    for i in range(flat.shape[0]):
        ok = ~np.isnan(flat[i, :, 0])
        if ok.all():
            continue
        if not ok.any():
            flat[i] = 0
            continue
        for k in range(2):
            flat[i, :, k] = np.interp(idx, idx[ok], flat[i, ok, k])
    return flat.reshape(uv.shape)


class Net(nn.Module):
    def __init__(self, d: int = 256, layers: int = 6, heads: int = 8, n_params: int = 0, hybrid: bool = False, ops: bool = False,
                 residual: bool = False, contact_head: bool = False, geom: bool = False):
        super().__init__()
        self.geom = geom
        self.contact_head = contact_head
        self.last_contact_logits = None
        self.n_params = n_params
        self.hybrid = hybrid
        self.ops = ops
        self.residual = residual
        self.obj_in = nn.Sequential(nn.Linear(T * 4 + 3 + (1 if n_params else 0) + (T * 2 if hybrid or residual else 0) + (4 if ops else 0)
                                              + (T * 3 + 1 if geom else 0), 512),
                                    nn.GELU(), nn.Linear(512, d))
        if n_params:
            self.param_in = nn.Sequential(nn.Linear(n_params, 128), nn.GELU(), nn.Linear(128, d))
        self.disc_in = nn.Sequential(nn.Linear(4, 128), nn.GELU(), nn.Linear(128, d))
        self.ins_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.type_emb = nn.Parameter(torch.zeros(4 if n_params else 3, d))  # 3 keeps v1 checkpoints loadable
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.obj_out = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, T * 2))
        self.ins_out = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, T * 2))
        if contact_head:
            self.contact_out = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, T))
        for head in (self.obj_out, self.ins_out):  # start at "change nothing"
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, obj_feat, obj_mask, disc_feat, disc_mask, params=None):
        B, N, _ = obj_feat.shape
        o = self.obj_in(obj_feat) + self.type_emb[0]
        dsc = self.disc_in(disc_feat) + self.type_emb[1]
        ins = self.ins_tok.expand(B, 1, -1) + self.type_emb[2]
        toks, pads = [o, dsc], [~obj_mask, ~disc_mask]
        if self.n_params:
            toks.append(self.param_in(params)[:, None] + self.type_emb[3])
            pads.append(torch.zeros(B, 1, dtype=torch.bool, device=o.device))
        x = torch.cat(toks + [ins], 1)
        pad = torch.cat(pads + [torch.zeros(B, 1, dtype=torch.bool, device=x.device)], 1)
        h = self.enc(x, src_key_padding_mask=pad)
        if self.contact_head:
            self.last_contact_logits = self.contact_out(h[:, :N])  # (B, N, T)
        return self.obj_out(h[:, :N]).view(B, N, T, 2), self.ins_out(h[:, -1]).view(B, T, 2)


def geom_features(src_uv, r_px, discs, disc_mask, t_e):
    """(B,N,T*3+1): signed gap to the nearest disc (px/100, clipped), its unit normal, and the closest approach after t_e."""
    B, N = r_px.shape
    p = interp_fill(src_uv)  # pixels
    c = discs[:, None, None, :, :2]  # (B,1,1,M,2)
    dv = p[:, :, :, None, :] - c  # (B,N,T,M,2)
    dist = np.linalg.norm(dv, axis=-1)
    gap = dist - r_px[:, :, None, None] - discs[:, None, None, :, 2]
    gap = np.where(disc_mask[:, None, None, :], gap, np.inf)
    k = gap.argmin(-1)  # (B,N,T)
    g = np.take_along_axis(gap, k[..., None], -1)[..., 0]
    nv = np.take_along_axis(dv, k[..., None, None].repeat(2, -1), -2)[..., 0, :]
    nv = nv / np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-6)
    has = disc_mask.any(1)[:, None, None]
    g = np.where(has, np.clip(g / 100.0, -1.0, 2.0), 2.0)
    nv = np.where(has[..., None], nv, 0.0)
    after = np.arange(T)[None, None] >= t_e[:, None, None]
    ca = np.where(after, g, 2.0).min(-1, keepdims=True)
    return np.concatenate([g, nv.reshape(B, N, -1), ca], -1).astype(np.float32)


def features(src_uv, r_px, obj_mask, discs, disc_mask, static, t_e, obj_mass=None, phys_uv=None, ops=None, geom=False):
    """numpy batch -> torch inputs. src_uv (B,N,T,2) pixels (NaN = unseen), r_px (B,N), discs (B,M,3)."""
    B, N = r_px.shape
    vis = ~np.isnan(src_uv[..., 0])
    filled = interp_fill(src_uv) / W_REF
    p0 = filled[np.arange(B)[:, None], np.arange(N)[None], t_e[:, None]]  # (B,N,2)
    rel = filled - p0[:, :, None]
    after = (np.arange(T)[None] >= t_e[:, None]).astype(np.float32)  # (B,T)
    obj = np.concatenate([rel, vis[..., None].astype(np.float32), np.repeat(after[:, None, :, None], N, 1)], -1).reshape(B, N, -1)
    obj = np.concatenate([obj, p0, (r_px / W_REF)[..., None]], -1)
    if obj_mass is not None:
        obj = np.concatenate([obj, obj_mass[..., None]], -1)
    if ops is not None:  # (op (B,), op_obj (B,), force_px (B,2)): per-object delete/force flags and arrow
        op, op_obj, fpx = ops
        f = np.zeros((B, N, 4), np.float32)
        for bi in range(B):
            k = int(op_obj[bi])
            if 0 <= k < N and op[bi] in (1, 2):
                f[bi, k, 0] = float(op[bi] == 1)
                f[bi, k, 1] = float(op[bi] == 2)
                f[bi, k, 2:] = fpx[bi] / 12.8
        obj = np.concatenate([obj, f], -1)
    if phys_uv is not None:  # hybrid: physics prediction relative to the source position at t_e
        ph = interp_fill(phys_uv) / W_REF - p0[:, :, None]
        obj = np.concatenate([obj, np.nan_to_num(ph).reshape(B, N, -1)], -1)
    if geom:
        obj = np.concatenate([obj, geom_features(src_uv, r_px, discs, disc_mask, t_e)], -1)
    dfeat = np.concatenate([discs[..., :2] / W_REF, discs[..., 2:3] / W_REF, np.repeat(static[:, None, None], discs.shape[1], 1).astype(np.float32)], -1)
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
    return t(obj * obj_mask[..., None]), t(obj_mask, torch.bool), t(dfeat * disc_mask[..., None]), t(disc_mask, torch.bool), t(filled)


def load_split(*dirs: Path) -> dict:
    out = []
    for d in dirs:
        d = Path(d)
        pd_ = d.parent / f"{d.name}_phys"
        for f in sorted(d.glob("shard_*.npz")):
            z = dict(np.load(f))
            if (pd_ / f.name).exists():
                z.update(dict(np.load(pd_ / f.name)))
            if "op" not in z:  # data from before round 3: every sample is an ADD
                S_ = len(z["t_e"])
                z.update(op=np.zeros(S_, np.int8), op_obj=np.full(S_, -1, np.int8), force_px=np.zeros((S_, 2), np.float32))
            out.append(z)
    keys = set.intersection(*[set(z) for z in out]) - {"meta"}
    return {k: np.concatenate([z[k] for z in out]) for k in keys}


def augment(b: dict, rng) -> dict:
    b = {k: v.copy() for k, v in b.items()}
    B = len(b["t_e"])
    sigma = rng.uniform(0, 2.0, (B, 1, 1, 1))
    b["src_uv"] = b["src_uv"] + rng.normal(0, 1, b["src_uv"].shape) * sigma
    drop = rng.random(b["src_uv"].shape[:3]) < 0.05
    b["src_uv"][drop] = np.nan
    b["r_px"] = b["r_px"] * rng.uniform(0.85, 1.15, b["r_px"].shape)
    b["discs"][..., 2] *= rng.uniform(0.85, 1.15, b["discs"].shape[:2])
    flip = rng.random(B) < 0.5
    for k in ("src_uv", "tgt_uv", "phys_uv"):
        if k in b:
            b[k][flip, ..., 0] = W_REF - b[k][flip, ..., 0]
    b["ins_uv"][flip, :, 0] = W_REF - b["ins_uv"][flip, :, 0]
    b["discs"][flip, :, 0] = np.where(b["disc_mask"][flip], W_REF - b["discs"][flip, :, 0], 0)
    if "force_px" in b:
        b["force_px"][flip, 0] *= -1
    if "params" in b:  # mirror the camera yaw; wall geometry is only approximately consistent under a flip
        b["params"][flip, 10] *= -1
    return b


def run_batch(net, b, device):
    oracle = getattr(net, "n_params", 0) > 0
    residual = getattr(net, "residual", False)
    use_phys = getattr(net, "hybrid", False) or residual
    ops = (b["op"], b["op_obj"], b["force_px"]) if getattr(net, "ops", False) else None
    obj, om, dfeat, dm, filled = features(b["src_uv"], b["r_px"], b["obj_mask"], b["discs"], b["disc_mask"], b["static"], b["t_e"],
                                          b["obj_mass"] if oracle else None, b["phys_uv"] if use_phys else None, ops,
                                          getattr(net, "geom", False))
    obj, om, dfeat, dm, filled = (x.to(device) for x in (obj, om, dfeat, dm, filled))
    params = torch.as_tensor(b["params"], dtype=torch.float32, device=device) if oracle else None
    d_obj, d_ins = net(obj, om, dfeat, dm, params)
    base = filled
    if residual:  # static interventions: anchor on the physics prediction
        phys = torch.as_tensor(interp_fill(b["phys_uv"]) / W_REF, dtype=torch.float32, device=device)
        st = torch.as_tensor(np.asarray(b["static"], bool), device=device)[:, None, None, None]
        base = torch.where(st, phys, filled)
    pred_obj = base + d_obj
    centre = torch.as_tensor(b["discs"][:, 0, :2] / W_REF, device=device)
    static = torch.as_tensor(b["static"], device=device)
    pred_ins = centre[:, None] + d_ins * (~static)[:, None, None]
    return pred_obj, pred_ins


CONTACT_W, CONTACT_POS_W = 0.1, 5.0


def contact_loss(logits, b, device):
    lab = torch.as_tensor(b["contact"], dtype=torch.float32, device=device)
    after = torch.as_tensor(np.arange(T)[None] >= b["t_e"][:, None], device=device)
    m = after[:, None] & torch.as_tensor(b["obj_mask"], device=device)[..., None]
    pw = torch.tensor(CONTACT_POS_W, device=device)
    return F.binary_cross_entropy_with_logits(logits[m], lab[m], pos_weight=pw)


def loss_fn(pred_obj, pred_ins, b, device):
    tgt = torch.as_tensor(b["tgt_uv"] / W_REF, device=device)
    tin = torch.as_tensor(b["ins_uv"] / W_REF, device=device)
    after = torch.as_tensor(np.arange(T)[None] >= b["t_e"][:, None], device=device)
    m = after[:, None] & torch.as_tensor(b["obj_mask"], device=device)[..., None] & ~torch.isnan(tgt[..., 0])
    lo = (pred_obj - torch.nan_to_num(tgt)).abs().sum(-1)[m].mean()
    mi = after & ~torch.isnan(tin[..., 0]) & ~torch.as_tensor(b["static"], device=device)[:, None]
    li = (pred_ins - torch.nan_to_num(tin)).abs().sum(-1)[mi].mean() if mi.any() else pred_ins.sum() * 0
    return lo + 0.5 * li, lo, li


@torch.no_grad()
def evaluate(net, data, device, bs=512):
    net.eval()
    tot, null, n = 0.0, 0.0, 0
    tp = fp = fn = 0
    for s in range(0, len(data["t_e"]), bs):
        b = {k: v[s:s + bs] for k, v in data.items()}
        po, _ = run_batch(net, b, device)
        if getattr(net, "contact_head", False) and "contact" in b:
            lab = torch.as_tensor(b["contact"], device=device)
            aft = torch.as_tensor(np.arange(T)[None] >= b["t_e"][:, None], device=device)
            cm = aft[:, None] & torch.as_tensor(b["obj_mask"], device=device)[..., None]
            pr = net.last_contact_logits > 0
            tp += int((pr & lab & cm).sum()); fp += int((pr & ~lab & cm).sum()); fn += int((~pr & lab & cm).sum())
        tgt = torch.as_tensor(b["tgt_uv"] / W_REF, device=device)
        src = torch.as_tensor(interp_fill(b["src_uv"]) / W_REF, device=device)
        after = torch.as_tensor(np.arange(T)[None] >= b["t_e"][:, None], device=device)
        m = after[:, None] & torch.as_tensor(b["obj_mask"], device=device)[..., None] & ~torch.isnan(tgt[..., 0])
        tot += float((po - torch.nan_to_num(tgt)).norm(dim=-1)[m].sum())
        null += float((src - torch.nan_to_num(tgt)).norm(dim=-1)[m].sum())
        n += int(m.sum())
    net.train()
    out = {"err_px": tot / n * W_REF, "null_px": null / n * W_REF, "track_pes": 1 - tot / max(null, 1e-9)}
    if tp + fp + fn:
        out.update(contact_p=tp / max(tp + fp, 1), contact_r=tp / max(tp + fn, 1), contact_f1=2 * tp / max(2 * tp + fp + fn, 1))
    return out


def train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = load_split(a.data / "train", *a.extra_train)
    vals = {d.name: load_split(d) for d in sorted(a.data.iterdir()) if d.is_dir() and d.name.startswith(("val", "test")) and not d.name.endswith("_phys")}
    if a.hybrid or a.residual:
        assert "phys_uv" in tr and all("phys_uv" in v for v in vals.values()), "run scripts/precompute_physics2d.py first"
    if a.ops:
        assert "op" in tr, "data without delete/force fields"
    if a.contact_head:
        assert "contact" in tr, "data without contact labels (gen_track_pairs.py from round 4)"
    net = Net(n_params=tr["params"].shape[1] if a.oracle_params else 0, hybrid=a.hybrid, ops=a.ops, residual=a.residual,
              contact_head=a.contact_head, geom=a.geom).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    n = len(tr["t_e"])
    steps = a.epochs * (n // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "train_log.jsonl", "a")
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        perm = rng.permutation(n)
        for s in range(0, n - a.bs + 1, a.bs):
            b = augment({k: v[perm[s:s + a.bs]] for k, v in tr.items()}, rng)
            po, pi = run_batch(net, b, device)
            loss, lo, li = loss_fn(po, pi, b, device)
            if a.contact_head:
                loss = loss + CONTACT_W * contact_loss(net.last_contact_logits, b, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print({"step": step, "loss": round(loss.item(), 5), "obj": round(lo.item(), 5), "ins": round(li.item(), 5),
                       "sec": round(time.time() - t0)}, flush=True)
        rec = {"epoch": ep + 1, **{f"{k}_{m}": round(v, 4) for k, d in vals.items() for m, v in evaluate(net, d, device).items()}}
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        torch.save({"state": net.state_dict(), "n_params": net.n_params, "hybrid": net.hybrid, "ops": net.ops, "residual": net.residual,
                    "contact_head": net.contact_head, "geom": net.geom},
                   a.out / "model.pt")


def load(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu")
    net = Net(n_params=ck.get("n_params", 0), hybrid=ck.get("hybrid", False), ops=ck.get("ops", False), residual=ck.get("residual", False),
              contact_head=ck.get("contact_head", False), geom=ck.get("geom", False))
    net.load_state_dict(ck["state"])
    return net.eval()


@torch.no_grad()
def predict(net, inputs: dict, t_e: int, T_: int, W: int, H: int) -> dict:
    """PCVE/real inputs (tracks.load_case(...)['inputs']) -> {key: (T_, 2) pixels}. Pixels are rescaled to the
    1280-wide frame the model was trained in."""
    from tracks import INS
    names = [k for k in inputs if k != INS][:6]
    s = W_REF / W
    src = np.full((1, 6, T, 2), np.nan, np.float32)
    r = np.zeros((1, 6), np.float32)
    om = np.zeros((1, 6), bool)
    for i, k in enumerate(names):
        uv = inputs[k]["uv"][:T]
        src[0, i, :len(uv)] = uv * s
        r[0, i], om[0, i] = inputs[k]["r"] * s, True
    ins = inputs[INS]
    discs = np.zeros((1, 8, 3), np.float32)
    dm = np.zeros((1, 8), bool)
    is_op = ins.get("op") in ("delete", "force")
    dl = [] if is_op else (ins.get("discs") or [(ins["c"][0], ins["c"][1], ins["r"])])
    for j, (x, y, rr) in enumerate(dl[:8]):  # plank / stroke = chain of static discs
        discs[0, j] = [x * s, y * s, rr * s]
        dm[0, j] = True
    b = {"src_uv": src, "r_px": r, "obj_mask": om, "discs": discs, "disc_mask": dm,
         "static": np.array([bool(ins.get("static", False))]), "t_e": np.array([t_e])}
    opd = ins if is_op else None  # inputs[INS] = {"op": "delete"|"force", "target": name, "force": (fx, fy) px/frame}
    if getattr(net, "ops", False):
        k = names.index(opd["target"]) if opd and opd["target"] in names else -1
        b["op"] = np.array([{"delete": 1, "force": 2}.get(opd["op"], 0) if opd else 0])
        b["op_obj"] = np.array([k])
        b["force_px"] = np.array([np.asarray(opd.get("force", (0.0, 0.0)), np.float32) * s if opd else np.zeros(2, np.float32)])
    if getattr(net, "hybrid", False) or getattr(net, "residual", False):
        import track_physics2d as P
        ph = P.predict(inputs, t_e, T)  # in the input pixel frame
        b["phys_uv"] = np.full((1, 6, T, 2), np.nan, np.float32)
        for i, k in enumerate(names):
            b["phys_uv"][0, i, :len(ph[k])] = ph[k][:T] * s
    po, pi = run_batch(net, b, "cpu")
    out = {k: (po[0, i].numpy() * W_REF / s)[:T_] for i, k in enumerate(names)}
    out[INS] = (pi[0].numpy() * W_REF / s)[:T_]
    if is_op:
        out[INS] = np.full((T_, 2), np.nan, np.float32)
        if opd["op"] == "delete" and opd["target"] in out:
            out[opd["target"]][t_e:] = np.nan
    elif bool(ins.get("static", False)):  # static obstacle: stays at its geometric centre (run_batch anchors disc 0)
        c = np.mean(np.array(dl)[:, :2], 0) if len(dl) > 1 else np.array(ins["c"])
        out[INS] = np.repeat(np.asarray(c, np.float32)[None], T_, 0)
    for k in names:  # frames before t_e are the source as filmed
        uv = inputs[k]["uv"]
        out[k][:t_e] = np.where(np.isnan(uv[:t_e]), out[k][:t_e], uv[:t_e])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--data", type=Path, default=Path("data/tracks_v1"))
    ap.add_argument("--out", type=Path, default=Path("runs/track_model/v1"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--oracle-params", action="store_true", help="diagnostic: feed true physical parameters")
    ap.add_argument("--seed", type=int, default=0, help="init + batch order + augmentation seed")
    ap.add_argument("--hybrid", action="store_true", help="D: add the physics2d prediction channel")
    ap.add_argument("--ops", action="store_true", help="round 3: delete/force flags and force arrow per object")
    ap.add_argument("--residual", action="store_true", help="round 4: physics-anchored output for static interventions")
    ap.add_argument("--contact-head", action="store_true", help="round 4: auxiliary 3D-contact head (BCE, weight 0.1)")
    ap.add_argument("--geom", action="store_true", help="round 4: relative-geometry inputs (signed gap, normal, closest approach)")
    ap.add_argument("--extra-train", type=Path, nargs="*", default=[], help="additional training shard dirs")
    train(ap.parse_args())
