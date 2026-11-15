"""Oracle-trajectory sprite render for PCVE ADD cases (renderer upper bound for a decoupled pipeline).

Physics is taken from the ground truth, appearance is not: each object's pixels are cut from the SOURCE
video (the inserted object from the paste frame, as in eval_pcve_paste.py) and translated so its centroid
follows the GroundedSAM2 track of the GT edited video, over a clean plate of the source (per-pixel median
of frames where no tracked object covers the pixel, inpainted where none does). Writes
  predictions/sprite_oracle/videos/<scene>/<case>.mp4   (raw composite, 1280x720, 96 frames, 24 fps)
  runs/oracle_sprites/<case>_region.npy                 (49 x 272 x 480 bool: where objects are or were)
and prints, per case, the first frame where any GT track leaves its source track (consequence onset).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pcve_paste as E  # noqa: E402

CACHE = E.ROOT / "third_party/PCVE-RigidBench/eval/metrics/gt_tracks_gsam2"
OUT = E.ROOT / "runs/oracle_sprites"
MW, MH = 640, 360  # harness mask grid
MAX_FRAC = float(__import__("os").environ.get("CR_MAX_FRAC", "0.03"))  # round 21: annotation-seeded tracks (books, boxes) may be larger


def tracks(path: Path) -> dict:
    z = np.load(path)
    names = sorted({k.split("__")[0] for k in z.files})
    out = {}
    for n in names:
        packed = z[f"{n}__mask"]
        m = np.unpackbits(packed, axis=-1, count=MW * MH).reshape(len(packed), MH, MW).astype(bool)
        area = z[f"{n}__area"].astype(np.float64).copy()
        area[m.reshape(len(m), -1).mean(1) > MAX_FRAC] = 0  # a "track" covering >3% of the frame grabbed the table
        out[n] = {"uv": z[f"{n}__uv"].astype(np.float32), "area": area, "mask": m}
    if __import__("os").environ.get("R93_EXTRA"):  # round 93: instruction-grounded target tracks (r75 resolver masks)
        xf = E.ROOT / "runs/r93/extra" / Path(path).name
        if xf.exists():
            x = np.load(xf)
            for n in sorted({k.split("__")[0] for k in x.files}):
                m = np.unpackbits(x[f"{n}__mask"], axis=-1, count=MW * MH).reshape(-1, MH, MW).astype(bool)
                out[n] = {"uv": x[f"{n}__uv"].astype(np.float32), "area": x[f"{n}__area"].astype(np.float64), "mask": m}
    return out


def match(gt: dict, st: dict, f: int = 1, max_px: float = 25.0) -> dict:
    """Tracker names are generic (stone_0..2), so pair GT objects with source objects by centroid distance at
    frame f (greedy); GT objects left unpaired are the inserted ones. Returns {gt_name: src_name or None}."""
    pairs = []
    for g in gt:
        for n in st:
            if gt[g]["area"][f] > 0 and st[n]["area"][f] > 0:
                pairs.append((float(np.linalg.norm(gt[g]["uv"][f] - st[n]["uv"][f])), g, n))
    out, used = {g: None for g in gt}, set()
    for d, g, n in sorted(pairs):
        if d <= max_px and out[g] is None and n not in used:
            out[g] = n
            used.add(n)
    return out


def full(m: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def clean_plate(src: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Per-pixel median over uncovered frames, chunked by rows to bound memory; inpaint the rest."""
    T, H, W, _ = src.shape
    plate = np.zeros((H, W, 3), np.uint8)
    never = np.zeros((H, W), bool)
    for y0 in range(0, H, 60):
        s = src[:, y0:y0 + 60].astype(np.float32)
        c = cover[:, y0:y0 + 60]
        s[c] = np.nan
        med = np.nanmedian(s, axis=0)
        bad = np.isnan(med[..., 0])
        never[y0:y0 + 60] = bad
        plate[y0:y0 + 60] = np.nan_to_num(med).clip(0, 255).astype(np.uint8)
    if never.any():
        plate = cv2.inpaint(plate, never.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    return plate


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((E.EVAL / "benchmark_manifest.json").read_text())
    report = []
    for e in [x for x in manifest["edits"] if x["edit_kind"] == "ADD"]:
        gt_f = next(CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
        key = gt_f.name.split("__")[-1]
        src_f = CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__{key}"
        gt, st = tracks(gt_f), tracks(src_f)
        src, tgt = E.read(E.EVAL / e["source_video"]), E.read(E.EVAL / e["edited_video"])
        T, H, W, _ = src.shape
        t_e = int(e.get("applies_from_frame") or 0)
        paste, _ = E.build_paste(src, tgt, t_e)
        Tt = min(T, len(next(iter(gt.values()))["uv"]))
        pair = match(gt, st, f=t_e)
        # consequence onset: first frame where a matched object moves >= 6 px away from its source track
        onset = None
        for t in range(t_e, Tt):
            for g, n in pair.items():
                if n and gt[g]["area"][t] > 0 and st[n]["area"][t] > 0 and \
                        np.linalg.norm(gt[g]["uv"][t] - st[n]["uv"][t]) >= 6:
                    onset = t; break
            if onset is not None:
                break
        # clean plate from the source with all source-tracked objects removed
        cover = np.zeros((T, H, W), bool)
        k = np.ones((15, 15), np.uint8)
        for n in st:
            for t in range(min(T, len(st[n]["mask"]))):
                if st[n]["area"][t] > 0:
                    cover[t] |= cv2.dilate(full(st[n]["mask"][t], W, H).astype(np.uint8), k).astype(bool)
        plate = clean_plate(src, cover)
        # sprites: existing objects from the first source frame where they are tracked; new ones from the paste
        sprites = {}
        for n in gt:
            sn = pair[n]
            if sn is not None:
                f0 = int(np.argmax(st[sn]["area"] > 0)); img = src[f0]; m = full(st[sn]["mask"][f0], W, H)
            else:
                f0 = int(np.argmax(gt[n]["area"][t_e:] > 0)) + t_e; img = paste[f0]; m = full(gt[n]["mask"][f0], W, H)
            m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            sprites[n] = (img[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1], np.array([xs.mean() - x0, ys.mean() - y0]))
        out = src.copy()
        sx, sy = W / 1280.0, H / 720.0  # tracker uv is in source pixels
        for t in range(t_e, Tt):
            fr = plate.copy()
            order = sorted([n for n in sprites if gt[n]["area"][t] > 0], key=lambda n: gt[n]["uv"][t][1])
            for n in order:
                img, m, c = sprites[n]
                u, v = gt[n]["uv"][t][0] * sx, gt[n]["uv"][t][1] * sy
                x0, y0 = int(round(u - c[0])), int(round(v - c[1]))
                h, w = m.shape
                xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
                if xa >= xb or ya >= yb:
                    continue
                mm = m[ya - y0:yb - y0, xa - x0:xb - x0]
                fr[ya:yb, xa:xb][mm] = img[ya - y0:yb - y0, xa - x0:xb - x0][mm]
            out[t] = fr
        E.write(E.EVAL / "predictions/sprite_oracle/videos" / e["scene"] / f"{e['case_id']}.mp4", out)
        # region at the generation resolution: everything any object covers in source or GT, dilated
        reg = cover.copy()
        for n in gt:
            for t in range(Tt):
                if gt[n]["area"][t] > 0:
                    reg[t] |= full(gt[n]["mask"][t], W, H)
        small, t_small = E.down(reg.astype(np.uint8) * 255, t_e)
        r = np.stack([cv2.dilate((f > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) for f in small]).astype(bool)
        r[:t_small] = False
        np.save(OUT / f"{e['case_id']}_region.npy", r)
        report.append({"case": e["case_id"], "t_e": t_e, "onset_frame_24fps": onset, "match": pair,
                       "plate_inpainted_frac": round(float(cover.all(0).mean()), 4), "region_frac": round(float(r[t_small:].mean()), 3)})
        print(report[-1], flush=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
