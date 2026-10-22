"""Round 12 real-video blind review: none / physics / v5 x0.6 / v6 x0.6 on the 19 real clip pairs.

Per pair a 3x2 grid of 640x360 panels at 24 fps: A B C on top, D and the unedited source (labelled, not a choice)
below; the variant behind each letter is a per-pair random permutation (md5-seeded). Writes runs/review_r12/
videos/<pair>.mp4, key.json (pair -> letter -> variant; not for the rater), pairs.json and index.html.

Usage: build_review_e2e.py --inputs runs/e2e_real_inputs --gen runs/e2e_real --variants v5x06,v6x06 --out runs/review_r12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_pcve_paste as E  # noqa: E402

PW, PH = 640, 360


def panel(frames, lab):
    out = np.stack([cv2.resize(f, (PW, PH), interpolation=cv2.INTER_AREA) for f in frames])
    for f in out:
        w = 46 if len(lab) == 1 else 112
        cv2.rectangle(f, (6, 6), (6 + w, 56), (0, 0, 0), -1)
        if len(lab) == 1:
            cv2.putText(f, lab, (12, 49), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 0), 3, cv2.LINE_AA)
        else:
            cv2.putText(f, lab, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.rectangle(f, (0, 0), (PW - 1, PH - 1), (255, 255, 255), 2)
    return out


def fit(v, n):
    return v[:n] if len(v) >= n else np.concatenate([v, np.repeat(v[-1:], n - len(v), 0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--variants", default="v5x06,v6x06")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta", type=Path, default=E.ROOT / "runs/review_r6d/pairs.json")
    a = ap.parse_args()
    info = {p["pair"]: p for p in json.loads(a.meta.read_text())}
    names = ["none", "physics"] + a.variants.split(",")
    (a.out / "videos").mkdir(parents=True, exist_ok=True)
    key, pairs = {}, []
    for d in sorted(x for x in a.inputs.iterdir() if (x / "meta.json").exists()):
        pid = d.name
        vids = {"none": E.read(d / "none.mp4"), "physics": E.read(d / "physics.mp4")}
        for v in a.variants.split(","):
            vids[v] = E.read(a.gen / v / f"{pid}.mp4")
        src = E.read(d / "src.mp4")
        n = len(src)
        order = list(np.random.default_rng(int(hashlib.md5((pid + "R12").encode()).hexdigest()[:8], 16)).permutation(names))
        letters = "ABCD"[: len(order)]
        ps = [panel(fit(vids[o], n), lab) for o, lab in zip(order, letters)] + [panel(src, "SOURCE")]
        ps += [np.zeros_like(ps[0])] * (6 - len(ps))
        grid = np.concatenate([np.concatenate(ps[:3], 2), np.concatenate(ps[3:6], 2)], 1)
        iio.imwrite(a.out / "videos" / f"{pid}.mp4", grid, fps=24, codec="libx264", quality=8, macro_block_size=8)
        key[pid] = dict(zip(letters, order))
        pairs.append({"pair": pid, "clip": info.get(pid, {}).get("clip", pid.rsplit("__", 1)[0]),
                      "intervention": info.get(pid, {}).get("intervention", "")})
        print(pid, key[pid], flush=True)
    (a.out / "key.json").write_text(json.dumps(key, indent=1))
    (a.out / "pairs.json").write_text(json.dumps(pairs, indent=1))
    tpl = (Path(__file__).resolve().parent / "review_r12_template.html").read_text(encoding="utf-8")
    (a.out / "index.html").write_text(tpl.replace("__PAIRS__", json.dumps(pairs, ensure_ascii=False)), encoding="utf-8")
    print(len(pairs), "pairs")


if __name__ == "__main__":
    main()
