"""Round 69 set R survey (no GPU): cheap contact sheets for picking removal clips.
Per clip: small decode, motion profile (fraction of changed pixels between consecutive frames at 160 px), tiles at chosen
frames with the source frame number. -> runs/r69/rm/survey/sheet_<set>_<k>.jpg + motion_<set>.json
Usage (venv cosmos25): python -I r69_rm_survey.py pisa|piq|iris|morph|detail ID[:f0,f1,...] ..."""
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r69/rm/survey"
sys.path.insert(0, str(R / "scripts"))
import r44_survey as S  # noqa: E402

PIQ_USED = {"0008", "0011", "0035", "0149", "0155", "0056"}
PIQ = ["0002", "0014", "0017", "0020", "0023", "0026", "0029", "0032", "0047", "0050", "0053", "0059", "0062", "0095",
       "0101", "0104", "0107", "0116", "0125", "0146", "0152", "0161", "0170", "0173", "0179", "0182", "0188", "0191",
       "0194", "0197"]
PISA_USED = {"0020", "0021", "0023", "0040", "0130", "0137", "0141"}


def clips():
    out = S.clips()
    for p in sorted((R / "data/piq_full/videos").glob("*_take-1_trimmed-*.mp4")):
        out[f"piq/{p.stem.split('trimmed-')[-1]}"] = p
    return out


def piq_id(num):
    p = next((R / "data/piq_full/videos").glob(f"{num}_*.mp4"))
    return f"piq/{p.stem.split('trimmed-')[-1]}"


def decode(p, tw):
    with av.open(str(p)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        fps = float(st.average_rate)
        w, h = st.codec_context.width, st.codec_context.height
        th = int(round(tw * h / w))
        fr = [f.to_ndarray(format="rgb24", width=tw, height=th) for f in c.decode(video=0)]
    return np.stack(fr), fps


def motion(fr):
    g = fr.mean(-1)
    g = g[:, ::2, ::2]
    d = np.abs(np.diff(g, axis=0)) > 18
    return d.mean((1, 2))


def tile(im, f, w):
    t = Image.fromarray(im).resize((w, int(round(w * im.shape[0] / im.shape[1]))), Image.BILINEAR)
    ImageDraw.Draw(t).text((2, t.height - 11), str(f), fill=(255, 255, 0))
    return np.asarray(t)


def row(cid, fr, fs, w, lab):
    ts = [tile(fr[min(f, len(fr) - 1)], f, w) for f in fs]
    r = Image.fromarray(np.concatenate(ts, 1))
    dr = ImageDraw.Draw(r)
    dr.rectangle([0, 0, 8 * len(lab), 11], fill=(0, 0, 0))
    dr.text((2, 0), lab, fill=(0, 255, 255))
    return np.asarray(r)


def save(rows, ncol, name):
    O.mkdir(parents=True, exist_ok=True)
    per = 12 * ncol if ncol > 1 else 10
    for k in range(0, len(rows), per):
        rs = rows[k:k + per]
        h = max(r.shape[0] for r in rs)
        w = max(r.shape[1] for r in rs)
        rs = [np.pad(r, ((0, h - r.shape[0]), (0, w - r.shape[1]), (0, 0))) for r in rs]
        while len(rs) % ncol:
            rs.append(np.zeros_like(rs[0]))
        cols = [np.concatenate(rs[i::ncol], 0) for i in range(ncol)]
        cols = [np.pad(c, ((0, 0), (0, 6), (0, 0)), constant_values=255) for c in cols]
        Image.fromarray(np.concatenate(cols, 1)).save(O / f"sheet_{name}_{k // per:02d}.jpg", quality=80)


def main():
    cl = clips()
    mode = sys.argv[1]
    rows, mo = [], {}
    if mode == "pisa":
        ids = [c for c in cl if c.startswith("pisa/") and c[5:] not in PISA_USED]
        if len(sys.argv) > 2:
            ids = [i for i in ids if sys.argv[2] <= i[5:] <= sys.argv[3]]
        for cid in ids:
            fr, fps = decode(cl[cid], 160)
            m = motion(fr)
            act = np.where(m > 0.004)[0]
            t0 = int(act[0]) if len(act) else 0
            t1 = int(act[-1]) if len(act) else len(fr) - 1
            fs = [max(0, t0 - 2), t0 + 10, t0 + 20, t0 + 32, min(len(fr) - 1, max(t0 + 45, t1 + 5))]
            mo[cid] = {"t0": t0, "t1": t1, "n": len(fr), "fps": fps}
            rows.append(row(cid, fr, fs, 116, f"{cid[5:]} t0={t0} t1={t1}"))
            print(cid, mo[cid], flush=True)
        save(rows, 3, f"pisa{sys.argv[2] if len(sys.argv) > 2 else ''}")
    elif mode in ("piq", "iris", "morph"):
        if mode == "piq":
            ids = [piq_id(n) for n in PIQ]
        elif mode == "iris":
            ids = [c for c in cl if c.startswith("iris/Hitting_cones/")] + [
                c for c in cl if c.startswith("iris/") and not c.startswith("iris/Hitting_cones/") and c.endswith("/01")]
        else:
            ids = [c for c in cl if c.startswith("morph/collision")]
        for cid in ids:
            fr, fps = decode(cl[cid], 320)
            m = motion(fr)
            n = len(fr)
            fs = [int(x) for x in np.linspace(0, n - 1, 8)] if mode != "piq" else [60, 90, 105, 120, 140, 165, 200, 239]
            act = np.where(m > 0.004)[0]
            mo[cid] = {"n": n, "fps": fps, "t0": int(act[0]) if len(act) else None, "t1": int(act[-1]) if len(act) else None}
            rows.append(row(cid, fr, fs, 192, f"{cid} n={n} fps={fps:.0f}"))
            print(cid, mo[cid], flush=True)
        save(rows, 1, mode)
    elif mode == "detail":
        name = sys.argv[2]
        for a in sys.argv[3:]:
            parts = a.split(":")
            cid, fs = parts[0], parts[1]
            cid = piq_id(cid) if cid.isdigit() and len(cid) == 4 else cid
            fs = [int(x) for x in fs.split(",")]
            tw = int(parts[3]) if len(parts) > 3 else 200
            if len(parts) > 2 and parts[2]:
                x0, y0, cw, chh = [int(v) for v in parts[2].split(",")]
                with av.open(str(cl[cid])) as c:
                    fps = float(c.streams.video[0].average_rate)
                    fr = {}
                    for i, f in enumerate(c.decode(video=0)):
                        if i in fs:
                            fr[i] = np.asarray(f.to_image().crop((x0, y0, x0 + cw, y0 + chh)))
                        if i >= max(fs):
                            break
                last = max(fr)
                fr = [fr.get(i, fr[last]) for i in range(max(fs) + 1)]
            else:
                fr, fps = decode(cl[cid], 320)
            rows.append(row(cid, fr, fs, tw, cid))
            print(cid, len(fr), fps, flush=True)
        save(rows, 1, f"detail_{name}")
    json.dump(mo, open(O / f"motion_{mode}{sys.argv[2] if mode == 'pisa' and len(sys.argv) > 2 else ''}.json", "w"),
              indent=0) if mo else None


if __name__ == "__main__":
    main()
