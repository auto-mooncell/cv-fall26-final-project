"""Round 70 H3 inputs on the r70 ADD set (runs/r70/eval_root/benchmark_manifest.json). id = <scene>__<case_id>.
  base     (cv)       runs/r70/base/<id>/{none.mp4, src.mp4, mask.png} at 960x544: none = the source with the inserted
                      object (GT frame 0's changed pixels, |RGB| > 25, opened 3x3, dilated 5x5; round 55's ADD input) held
                      static from frame 0. The same oracle insertion spec for every arm.
  contact  (cv)       round 47's measured contact rule, unchanged except the start frame (t_e = 0 here, so k = 1..95):
                      moving pixels |f - median(src[::2])| > 30, eroded, components >= 60 px; region = the inserted mask
                      dilated (7x7 max); contact at k: overlap >= 20 px, not falling, |blob bottom - region bottom| <=
                      max(8, 0.3 h). The mover's name = the source GroundedSAM2 track (benchmark phrase) overlapping the
                      blob most at k; with no contact, the source object that moves most. -> runs/r70/contact.json
  vlm      (cosmos25) Qwen3.5-27B (round 47's PF4 model): caption of the edited frame (round 55's CAP) and PF4 (round 47's
                      prompt, the measured fact, 6 edited frames 0..11 + 8 source frames 20..95) -> runs/r70/vlm.json
  inputs   (cv)       runs/r70/inputs_{B,MT,M}/<id>/{none.mp4, src.mp4, prompt.txt, meta.json}; zones runs/r70/zones/<id>.npz
      B   caption + the benchmark-style instruction; t_e 0 (frame 0 pinned with its latent group). = round 55b's B.
      MT  caption + PF4's prediction; source + insert pinned up to k_c - 6 (k_c = measured contact frame), then free.
      M   MT + the region channel: after k_c - 6, tokens outside one static box are pinned to none.mp4, inside generated.
          Box = bbox(inserted mask U source moving pixels at frames >= k_c - 6), padded 10 % (min 24 px) at 640x360.
          No contact measured -> empty region (M = the Copy input).
  root A   (cv)       runs/r70/h3_<A>/<id>__f1_s<seed>.npz -> eval_root/predictions/<A>_s<seed>/videos (1280x720)
Seeds 42, 2, 3; 8-step distilled H3 (round 59 default for large runs)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
O = R / "runs/r70"
ER = O / "eval_root"
W, H = 960, 544
CAP = ("Describe this scene for a video generator in 1-2 plain sentences: the setting and every object with its colour and "
       "position. Do not describe motion or the camera.")
CACHE = R / "third_party/PCVE-RigidBench/eval/metrics/gt_tracks_gsam2"
PHR = R / "third_party/PCVE-RigidBench/eval/metrics/text_prompts"
PRE = 6  # frames before the measured contact that stay pinned


def excluded():
    """cases whose inserted object is not on screen in GT frame 0 (insert mask < 50 px): an edited first frame cannot
    specify them, so every arm skips them (amendment 1). Written by base."""
    f = O / "excluded.json"
    return json.load(open(f)) if f.exists() else {}


def edits(all_=False):
    ex = {} if all_ else excluded()
    return {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(ER / "benchmark_manifest.json"))["edits"]
            if all_ or e["global_id"] not in ex}


def read(p, size=(W, H)):
    import av
    out = []
    with av.open(str(p)) as c:
        for f in c.decode(video=0):
            out.append(np.asarray(f.to_image().resize(size, Image.BICUBIC)))
    while len(out) < 96:
        out.append(out[-1])
    return np.stack(out[:96])


def base():
    import cv2
    import r30_inputs as R30
    ex = excluded()
    for i, e in edits(all_=True).items():
        d = O / "base" / i
        if (d / "none.mp4").exists() or e["global_id"] in ex:
            continue
        d.mkdir(parents=True, exist_ok=True)
        s, g = read(ER / e["source_video"]), read(ER / e["edited_video"])
        m = (np.abs(g[0].astype(np.int16) - s[0].astype(np.int16)).max(-1) > 25).astype(np.uint8)
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8)) > 0
        if m.sum() < 50:
            ex[e["global_id"]] = f"inserted object not on screen in GT frame 0 (insert mask {int(m.sum())} px)"
            json.dump(ex, open(O / "excluded.json", "w"), indent=1)
            print("EXCLUDED", i, ex[e["global_id"]], flush=True)
            continue
        n = s.copy()
        n[:, m] = g[0][m]
        R30.write(d / "none.mp4", n)
        R30.write(d / "src.mp4", s)
        Image.fromarray((m * 255).astype(np.uint8)).save(d / "mask.png")
        print("base", i, "mask px", int(m.sum()), flush=True)


def src_tracks(e):
    import glob
    fs = sorted(glob.glob(str(CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz")))
    if not fs:
        return {}
    sys.path.insert(0, str(R / "src"))
    import oracle_sprites as OS  # unpacks the harness's low-res masks, drops table-sized tracks
    return OS.tracks(Path(fs[0]))


def unpack(mask, t):
    return mask[t]


def contact():
    import r46_run as R46
    import r47_run as R47
    res = json.load(open(O / "contact.json")) if (O / "contact.json").exists() else {}
    for i, e in edits().items():
        if i in res:
            continue
        d = O / "base" / i
        fv = read(d / "src.mp4")
        m = np.asarray(Image.open(d / "mask.png")) > 0
        reg = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0
        ys, xs = np.nonzero(m)
        y_add = int(ys.max())
        bg = np.median(fv[::2].astype(np.float32), 0)
        prev, rows, hit, hitblob = None, [], None, None
        for k in range(1, 96):
            mv = R46.moving(fv[k], bg)
            b, ov = R47.blobs(mv, reg)
            if ov < 20:
                prev = None
                continue
            by, bx = np.nonzero(b)
            bot, xc, h = int(by.max()), float(bx.mean()), int(by.max() - by.min() + 1)
            falling = prev is not None and (bot - prev[0]) > max(4, abs(xc - prev[1]))
            near = abs(bot - y_add) <= max(8, 0.3 * h)
            rows.append([k, ov, bot, round(xc, 1), h, bool(falling), bool(near)])
            if hit is None and not falling and near:
                hit, hitblob = k, b
            prev = (bot, xc)
        st = src_tracks(e)
        phr = json.load(open(PHR / f"{e['scene']}.json"))["objects"] if (PHR / f"{e['scene']}.json").exists() else {}
        mover = None
        if st:
            if hit is not None:
                best = -1
                for n, v in st.items():
                    if v["area"][hit] <= 0:
                        continue
                    mk = np.asarray(Image.fromarray(unpack(v["mask"], hit).astype(np.uint8) * 255).resize((W, H))) > 0
                    o = int((mk & hitblob).sum())
                    if o > best:
                        best, mover = o, n
            if mover is None:
                disp = {n: float(np.nanmax(np.linalg.norm(v["uv"][v["area"] > 0] - v["uv"][v["area"] > 0][0], axis=1)))
                        for n, v in st.items() if (v["area"] > 0).sum() > 2}
                mover = max(disp, key=disp.get) if disp else None
        res[i] = {"contact": hit is not None, "k": hit, "t_s": None if hit is None else round(hit / 24, 2),
                  "mover": mover, "mover_en": "the " + phr.get(mover, (mover or "moving object").replace("_", " ")),
                  "frames": rows[:40]}
        json.dump(res, open(O / "contact.json", "w"), indent=1)
        print("contact", i, res[i]["contact"], res[i]["k"], res[i]["mover_en"], flush=True)
    print("contact yes", sum(v["contact"] for v in res.values()), "of", len(res))


def vlm():
    import r31_predict as P
    import r47_run as R47
    ct = json.load(open(O / "contact.json"))
    f = O / "vlm.json"
    out = json.load(open(f)) if f.exists() else {}
    m = None
    sz = lambda a: Image.fromarray(a).resize((640, 360), Image.BICUBIC)  # noqa: E731
    for i, e in edits().items():
        if i in out:
            continue
        if m is None:
            m = P.VLM("qwen35")
        d = O / "base" / i
        n, s = read(d / "none.mp4"), read(d / "src.mp4")
        c = ct[i]
        cap = m.ask([Image.fromarray(n[0])], CAP, max_new=100)
        fact = (R47.FACT_YES.format(mover=c["mover_en"][4:] if c["mover_en"].startswith("the ") else c["mover_en"],
                                    t=max(c["t_s"], 0.1)) if c["contact"]
                else R47.FACT_NO.format(mover=c["mover_en"][4:] if c["mover_en"].startswith("the ") else c["mover_en"]))
        q = R47.QPF4.format(scene=cap, edit=e["prompts"]["quantitative"]["en"], fact=fact)
        pf4 = m.ask([sz(n[j]) for j in (0, 2, 4, 6, 8, 11)] + [sz(s[j]) for j in (20, 32, 44, 56, 68, 80, 90, 95)], q,
                    max_new=600)
        out[i] = {"caption": cap, "fact": fact, "PF4": pf4}
        json.dump(out, open(f, "w"), indent=1)
        print("vlm", i, "|", cap[:120], "|", pf4[-300:].replace("\n", " "), flush=True)


def inputs():
    import os
    import r39b_inputs as C
    ct, vl = json.load(open(O / "contact.json")), json.load(open(O / "vlm.json"))
    (O / "zones").mkdir(parents=True, exist_ok=True)
    zinfo = {}
    for i, e in edits().items():
        if i not in vl:
            continue
        c, v, d = ct[i], vl[i], O / "base" / i
        te_m = max(0, c["k"] - PRE) if c["contact"] else 0
        z = np.zeros((96, 360, 640), bool)
        box = None
        if c["contact"]:
            import r46_run as R46
            fv = read(d / "src.mp4", (640, 360))
            bg = np.median(fv[::2].astype(np.float32), 0)
            u = np.asarray(Image.open(d / "mask.png").resize((640, 360))) > 0
            for k in range(te_m, 96):
                u |= R46.moving(fv[k], bg, thr=30)
            ys, xs = np.nonzero(u)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            px, py = max(24, int(0.1 * (x1 - x0))), max(24, int(0.1 * (y1 - y0)))
            box = [int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(640, x1 + px)), int(min(360, y1 + py))]
            z[te_m:, box[1]:box[3], box[0]:box[2]] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        zinfo[i] = {"box": box, "frac": round(float(z[-1].mean()), 3), "t_e_M": te_m}
        texts = {"B": e["prompts"]["quantitative"]["en"], "MT": C.clean(v["PF4"]), "M": C.clean(v["PF4"])}
        for arm, tx in texts.items():
            a = O / f"inputs_{arm}" / i
            a.mkdir(parents=True, exist_ok=True)
            for fn in ("none.mp4", "src.mp4"):
                if not (a / fn).exists():
                    os.symlink(d / fn, a / fn)
            (a / "prompt.txt").write_text(v["caption"].strip() + " " + tx.strip())
            json.dump({"pair": i, "t_e": 0 if arm == "B" else te_m, "frames": 96, "arm": f"r70 {arm}", "kind": "ADD"},
                      open(a / "meta.json", "w"))
    json.dump(zinfo, open(O / "zones.json", "w"), indent=1)
    fr = [z["frac"] for z in zinfo.values()]
    print("inputs", len(zinfo), "zone median frac", np.median(fr) if fr else None,
          "empty", sum(z["box"] is None for z in zinfo.values()), flush=True)


def root(arm):
    import av
    n = 0
    for i, e in edits().items():
        for s in (42, 2, 3):
            p = O / f"h3_{arm}" / f"{i}__f1_s{s}.npz"
            dst = ER / "predictions" / f"{arm}_s{s}" / "videos" / e["scene"] / f"{e['case_id']}.mp4"
            if not p.exists():
                continue
            n += 1
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            g = np.load(p)["gen"]
            with av.open(str(dst), "w") as c:
                st = c.add_stream("libx264", rate=24)
                st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
                st.options = {"crf": "18"}
                for f in g[:96]:
                    for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                        c.mux(pk)
                for pk in st.encode():
                    c.mux(pk)
    print(arm, "videos", n, flush=True)


if __name__ == "__main__":
    step = sys.argv[1]
    root(sys.argv[2]) if step == "root" else {"base": base, "contact": contact, "vlm": vlm, "inputs": inputs}[step]()
