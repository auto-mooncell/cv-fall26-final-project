"""Round 23 (direction B): state survival score. All inside the state region R (insert_mask, eroded by nothing), frames >= t_e.
For frame k: ds = mean |gen - source|, dt = mean |gen - target| over R; s(k) = ds / (ds + dt) (0 = the source state, 1 = the
filmed state). Reported:
  final     : mean s(k) over the last 8 frames (the settled state)
  survive   : 1 if final > 0.5
  revert_k  : first frame after the event end where s falls below 0.5 and stays below (None if never)
  copy      : 1 if gen stays within COPY of the source in R over the last 8 frames (nothing happened)
  third     : 1 if gen is far from BOTH source and target in R over the last 8 frames (something else appeared)
  trans     : (d_hold - d_gen) / d_hold on the zone, frames t_e .. event end: how much closer to the filmed event than holding
  bg        : mean |gen - target| outside the zone (0 for a composite), pre = same before t_e.
Nulls (each validated before the score is used): hold (source), target, cut (end state pasted into the zone from t_e),
dissolve (linear blend to the end state over the event), blur (zone blurred, no state), other (end state of the clip shifted)."""
import cv2
import numpy as np

COPY, FAR, LAST = 12.0, 30.0, 8


def enc_video(v, q=95):
    """T x H x W x 3 uint8 RGB -> JPEG blobs + offsets; ~1 MB per 49-frame 480x272 clip, 10x smaller than npz (scratch is full)."""
    blobs = [cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes() for f in v]
    return np.frombuffer(b"".join(blobs), np.uint8), np.cumsum([0] + [len(b) for b in blobs]).astype(np.int64)


def dec_video(buf, off):
    return np.stack([cv2.cvtColor(cv2.imdecode(buf[off[i]:off[i + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for i in range(len(off) - 1)])


def load_state_pair(path):
    """Compact pair -> dict(source, target, t_e, insert_mask, zone, meta). source = target with the zone held at the plate after t_e."""
    import json
    d = np.load(path)
    T = dec_video(d["tgt"], d["off"])
    te, z = int(d["t_e"]), d["zone"]
    plate = cv2.cvtColor(cv2.imdecode(d["plate"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    S = T.copy()
    S[te:][:, z] = plate[z]
    return {"source": S, "target": T, "t_e": te, "insert_mask": d["insert_mask"], "zone": z, "meta": json.loads(bytes(d["meta"]).decode())}


def score(gen, S, T, te, R, z, e1):
    g, s, t = (x.astype(np.float32) for x in (gen, S, T))
    n = len(g)
    if not R.any():
        return None
    ds = np.array([np.abs(g[k] - s[k]).mean(-1)[R].mean() for k in range(n)])
    dt = np.array([np.abs(g[k] - t[k]).mean(-1)[R].mean() for k in range(n)])
    sk = ds / np.maximum(ds + dt, 1e-6)
    last = range(n - LAST, n)
    final = float(np.mean(sk[n - LAST:]))
    e1 = int(min(max(e1, te + 1), n - 1))
    rev = None
    for k in range(e1, n):
        if (sk[k:] < 0.5).all():
            rev = k
            break
    ev = range(te, e1 + 1)
    dh = np.mean([np.abs(s[k] - t[k]).mean(-1)[z].mean() for k in ev])
    dg = np.mean([np.abs(g[k] - t[k]).mean(-1)[z].mean() for k in ev])
    bg = float(np.abs(g[te:] - t[te:]).mean(-1)[:, ~z].mean()) if (~z).any() else 0.0
    pre = float(np.abs(g[:te] - t[:te]).mean()) if te > 0 else 0.0
    return {"final": final, "survive": int(final > 0.5), "revert_k": rev, "copy": int(np.mean(ds[n - LAST:]) <= COPY),
            "third": int(np.mean(ds[n - LAST:]) > FAR and np.mean(dt[n - LAST:]) > FAR),
            "trans": float((dh - dg) / max(dh, 1e-6)), "bg": bg, "pre": pre, "curve": [round(float(x), 3) for x in sk[te:]],
            "ds_end": float(np.mean(ds[n - LAST:])), "dt_end": float(np.mean(dt[n - LAST:]))}


def nulls(S, T, te, z, e1):
    n = len(S)
    Q = np.median(T[-6:], axis=0).astype(np.uint8)
    m = z[..., None].astype(np.float32)
    e1 = int(min(max(e1, te + 1), n - 1))
    cut = S.copy()
    for k in range(te, n):
        cut[k][z] = Q[z]
    dis = S.copy().astype(np.float32)
    for k in range(te, n):
        a = min((k - te) / max(e1 - te, 1), 1.0)
        dis[k] = dis[k] * (1 - a * m) + Q * (a * m)
    blur = S.copy()
    for k in range(te, n):
        b = cv2.GaussianBlur(S[k], (31, 31), 0)
        blur[k][z] = b[z]
    return {"hold": S, "target": T, "cut": cut, "dissolve": np.clip(dis, 0, 255).astype(np.uint8), "blur": blur}
