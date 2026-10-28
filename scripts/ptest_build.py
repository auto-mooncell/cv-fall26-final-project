"""Round 21: real launch / collision clips from Perception Test (Google DeepMind, CC BY 4.0) -> data/real_ptest.

For every "Launching something" action in a static-camera video (metadata is_camera_moving == 0, landscape), cut a
segment from the last annotated frame of the launched object before the launch (so its box is exact at frame 0) to
3.5 s after the release (or the next launch), scaled to 1280x720, 30 fps, and write a manifest in the real_eval format
(id, clip, fps, num_frames, resolution, source with licence and frame range) plus the seed boxes for the tracker:
the launched object ("moving_0") and up to 5 other annotated objects that are on screen at frame 0 (candidate
blockers; people, tables and cloths dropped). Boxes are in 1280x720 pixels at segment frame 0.
usage: python scripts/ptest_build.py ANN_JSON VIDEO_DIR [NPROC]   (appends to data/real_ptest/manifest.json)
"""
from __future__ import annotations

import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path("/path/to/project")
OUT = ROOT / "data/real_ptest"
FF = str(ROOT / "cache/vace_site/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
W, H, FPS = 1280, 720, 30
SKIP = ("person", "table", "cloth", "hand", "chair", "floor", "wall", "sofa", "bed", "shelf", "desk", "carpet", "mat",
        "short", "shirt", "trouser", "pant", "dress", "jean", "skirt", "jacket", "sleeve", "sock", "shoe", "curtain",
        "door", "window", "cupboard", "cabinet", "wardrobe", "fridge", "oven", "tv", "monitor")  # worn / fixed things
ATTR = ("Perception Test (Patraucean et al., 'Perception Test: A Diagnostic Benchmark for Multimodal Video Models', "
        "NeurIPS 2023 Datasets and Benchmarks), Google DeepMind; https://github.com/google-deepmind/perception_test")


def box_at(o, f, lo):
    """(frame, normalised xyxy) of o's last annotated box in [lo, f], else None."""
    best = None
    for fi, b in zip(o.get("frame_ids", []), o["bounding_boxes"]):
        if lo <= fi <= f and b and (best is None or fi > best[0]):
            best = (fi, b)
    return best


def segments(vid, v):
    m = v["metadata"]
    if m["is_camera_moving"] or abs(m["resolution"][1] / m["resolution"][0] - 16 / 9) > 0.05:  # [H, W]; 16:9 only
        return []
    objs = {o["id"]: o for o in v["object_tracking"]}
    acts = sorted([a for a in v["action_localisation"] if a["label"] == "Launching something"], key=lambda a: a["frame_ids"][0])
    out = []
    for i, a in enumerate(acts):
        f0, f1 = a["frame_ids"]
        if not a["parent_objects"] or a["parent_objects"][0] not in objs:
            continue
        lo = objs[a["parent_objects"][0]]
        sb = box_at(lo, f0, f0 - 60)
        if sb is None:
            continue
        s = sb[0]
        nxt = acts[i + 1]["frame_ids"][0] - 1 if i + 1 < len(acts) else m["num_frames"] - 1
        e = min(nxt, f1 + 105, m["num_frames"] - 1)
        if e - f1 < 45 or f1 - s > 120:
            continue
        seeds = [{"name": "moving_0", "label": lo["label"], "box": sb[1], "launched": True}]
        for o in objs.values():
            if o["id"] == lo["id"] or any(k in o["label"].lower() for k in SKIP):
                continue
            b = box_at(o, s, s - 30)
            if b is None:
                continue
            x0, y0, x1, y1 = b[1]
            if (x1 - x0) * (y1 - y0) > 0.15 or x0 < 0.005 or y0 < 0.005 or x1 > 0.995 or y1 > 0.995:
                continue
            seeds.append({"name": f"static_{len(seeds) - 1}", "label": o["label"], "box": b[1], "launched": False})
        seeds = seeds[:6]
        for sd in seeds:
            x0, y0, x1, y1 = sd["box"]
            sd["box"] = [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)]
        out.append({"id": f"pt_{vid}_{i}", "vid": vid, "s": int(s), "e": int(e), "t_launch": [int(f0 - s), int(f1 - s)],
                    "launched_label": lo["label"], "seeds": seeds, "src_fps": m["frame_rate"], "src_res": m["resolution"]})
    return out


def cut(job):
    seg, vdir = job
    dst = OUT / "clips" / f"{seg['id']}.mp4"
    if not dst.exists():
        src = Path(vdir) / f"{seg['vid']}.mp4"
        if not src.exists():
            return None
        vf = f"select='between(n\\,{seg['s']}\\,{seg['e']})',setpts=N/({FPS}*TB),scale={W}:{H}:flags=area"
        r = subprocess.run([FF, "-v", "error", "-y", "-i", str(src), "-vf", vf, "-fps_mode", "cfr", "-r", str(FPS),
                            "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-an", str(dst)], capture_output=True)
        if r.returncode or not dst.exists():
            dst.unlink(missing_ok=True)
            return None
    n = seg["e"] - seg["s"] + 1
    return {"id": seg["id"], "clip": f"clips/{seg['id']}.mp4", "fps": float(FPS), "num_frames": n, "resolution": [W, H],
            "camera": "static (is_camera_moving = 0)", "category": "launch", "moving_objects": f"launched {seg['launched_label']}",
            "t_launch": seg["t_launch"], "seeds": seg["seeds"], "interventions": [],
            "source": {"dataset": "Perception Test (Google DeepMind)", "licence": "CC BY 4.0",
                       "licence_url": "https://creativecommons.org/licenses/by/4.0/", "attribution": ATTR,
                       "video_id": seg["vid"], "original_frames": [seg["s"], seg["e"]], "original_fps": seg["src_fps"],
                       "original_resolution": seg["src_res"], "modified": "cut and scaled to 1280x720"}}


def main():
    ann, vdir = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    segs = [s for vid, v in ann.items() for s in segments(vid, v)]
    print("segments", len(segs), "videos", len({s["vid"] for s in segs}), flush=True)
    with Pool(nproc) as p:
        rows = [r for r in p.imap(cut, [(s, vdir) for s in segs], chunksize=2) if r]
    mf = OUT / "manifest.json"
    old = json.loads(mf.read_text())["clips"] if mf.exists() else []
    have = {c["id"] for c in rows}
    clips = [c for c in old if c["id"] not in have] + rows
    mf.write_text(json.dumps({"clips": clips}, indent=1))
    print("wrote", len(rows), "clips; manifest", len(clips), flush=True)


if __name__ == "__main__":
    main()
