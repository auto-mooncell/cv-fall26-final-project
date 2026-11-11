"""Round 51a tracks: SAM 2.1-large video propagation (the model inside the PCVE harness tracker behind PES), prompted
directly with what we know at the prompt frame instead of a GroundingDINO text box (text boxes picked the wrong object for
the removed tunnel / book / carton): key = a positive point on the moving object, anchor = the added object's box,
removed = the vacated box (original only). Frames written at 640x360; masks stored packed on that grid.
  orig   the original window (key + removed)
  S L O  the H3 clips of rounds 49 / 50a / 50b
  copy vace kiwi void   the round-51 baselines
Prompts: runs/r51/prompts.json ("track" entries). -> runs/r51/tracks/<set>/<id>__s<seed>.npz ({name}__uv, __area, __mask)
Run in the PCVE eval env (void env + cache/pcve_eval_site). Copies split by claims. Usage: r51_track.py SET [SET ...]"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/path/to/project/scripts")
import r51_common as C  # noqa: E402

ARMS = ("S", "L", "O")
SX, SY = 640 / 960, 360 / 544


def clips(sets):
    its = C.items()
    for st in sets:
        for i, v in its.items():
            if st == "orig":
                yield st, i, 0, v, lambda v=v: C.src(v)
                continue
            for s in C.SEEDS:
                p = (Path(v["rdir"]) / f"h3_{st}" / f"{v['item']}__f3_s{s}.npz") if st in ARMS else C.O / st / f"{i}__s{s}.npz"
                if p.exists():
                    yield st, i, s, v, lambda p=p: np.load(p)["gen"]


def run(pred, vid, prompts):
    import torch
    from PIL import Image
    T = len(vid)
    out = {n: {"uv": np.full((T, 2), np.nan), "area": np.zeros(T), "mask": np.zeros((T, 640 * 360 // 8), np.uint8)}
           for n in prompts}
    ids = {k + 1: n for k, n in enumerate(prompts)}
    tmp = Path(tempfile.mkdtemp(prefix="r51trk_"))
    try:
        for k, fr in enumerate(vid):
            Image.fromarray(fr).save(tmp / f"{k:05d}.jpg", quality=95)
        f0 = min(p["frame"] for p in prompts.values())
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True, offload_state_to_cpu=True)
            for oid, n in ids.items():
                p = prompts[n]
                kw = ({"box": np.array([p["box"][0] * SX, p["box"][1] * SY, p["box"][2] * SX, p["box"][3] * SY], np.float32)}
                      if "box" in p else
                      {"points": np.array([[p["point"][0] * SX, p["point"][1] * SY]], np.float32),
                       "labels": np.array([1], np.int32)})
                pred.add_new_points_or_box(inference_state=st, frame_idx=int(p["frame"]), obj_id=oid, **kw)
            passes = list(pred.propagate_in_video(st, start_frame_idx=f0))
            passes += list(pred.propagate_in_video(st, start_frame_idx=f0, reverse=True))   # frames before the prompt
            for fidx, out_ids, logits in passes:
                for j, oid in enumerate(out_ids):
                    n = ids[int(oid)]
                    m = (logits[j] > 0).cpu().numpy().squeeze()
                    if m.sum():
                        ys, xs = np.nonzero(m)
                        out[n]["uv"][fidx] = [xs.mean(), ys.mean()]
                        out[n]["area"][fidx] = m.sum()
                        out[n]["mask"][fidx] = np.packbits(m.reshape(-1) > 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def main():
    pr = json.load(open(C.O / "prompts.json"))
    pred = None
    for st, i, s, v, load in clips(sys.argv[1:]):
        e = pr[i]["track"]
        names = {n: p for n, p in e.items() if (n != "removed" or st == "orig") and (n != "anchor" or st != "orig")}
        if not names:
            continue
        d = C.O / "tracks" / st
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"{i}__s{s}.npz"
        if dst.exists() or not C.claim(dst):
            continue
        if pred is None:
            from sam2.build_sam import build_sam2_video_predictor
            pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",
                                              str(C.R / "weights/sam2.1/sam2.1_hiera_large.pt"), device="cuda")
        vid = load()
        if vid.shape[1:3] != (360, 640):
            from PIL import Image
            vid = np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in vid])
        res = run(pred, vid, names)
        out = {}
        for n, r in res.items():
            out[f"{n}__uv"], out[f"{n}__area"], out[f"{n}__mask"] = r["uv"], r["area"], r["mask"]
        tmp = str(dst)[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **out)
        Path(tmp).rename(dst)
        print(st, i, s, {n: int(np.isfinite(r["uv"][:, 0]).sum()) for n, r in res.items()}, flush=True)


if __name__ == "__main__":
    main()
