"""Round 55b stage 1: reconstruction through each context channel (no edit; the target is the source clip itself).
The 20 PCVE-RigidBench scenes' baseline clips (96 frames, 24 fps, 1280x720).
  inputs  (cosmos25 + cv)  Qwen3-VL-32B captions -> runs/r55b/vlm.json; runs/r55b/inputs_<arm>/<scene>/{none.mp4, src.mp4
                           (both the source clip), prompt.txt, meta.json}. Arms:
                             B   frame 0 pinned (t_e 0, f1 feeding) + scene caption (no motion, 300-token limit)
                             P   frames 0..47 pinned (t_e 47) + the same caption
                             I   as B, plus soft source injection at sigma 0.7 (r25 --inject 0.7)
                             Bm  as B, with a motion caption (scene + how every object moves, in time order)
  root    (cosmos25)       runs/r55b/recon_root: the benchmark with one "edit" per scene whose target IS the source case
                           (case_id = source_case_id, edited_video = source_video), predictions/<arm>/videos from the
                           H3 npz (upscaled to 1280x720) and no_edit (the source; trajectory error ~0 by construction)
  summary                  trajectory error (px) per arm from predictions/<arm>/metrics.json -> runs/r55b/recon.json
Then the official harness: run_pcve_eval.py --benchmark-root runs/r55b/recon_root --precompute-tracks --no-pred-tracks;
--baseline <arm> --physics-only."""
import json
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
B = R / "data/benchmarks/PCVE-RigidBench-full"
O = R / "runs/r55b"
ER = O / "recon_root"
sys.path.insert(0, str(R / "scripts"))
ARMS = {"B": 0, "P": 47, "I": 0, "Bm": 0}
CAP = ("Describe this scene for a video generator in 1-3 plain sentences: the setting and every object with its colour and "
       "position. Do not describe motion or the camera.")
MOT = ("These are 8 frames, in time order, of a 4-second video from a fixed camera. Describe it for a video generator in "
       "2-5 plain sentences: first the setting and every object with its colour and position, then, in time order, how "
       "each object moves: direction, speed, what it hits, whether it bounces, stops, falls or slides, and where it ends.")


def scenes():
    m = json.load(open(B / "benchmark_manifest.json"))
    out = {}
    for e in m["edits"]:
        out.setdefault(e["scene"], e)
    return out


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def inputs():
    import r31_predict as P
    from PIL import Image
    vp = O / "vlm.json"
    vl = json.load(open(vp)) if vp.exists() else {}
    m = None
    for sc, e in scenes().items():
        if sc not in vl:
            if m is None:
                m = P.VLM("qwen3vl")
            s = read(B / e["source_video"])
            ks = np.round(np.linspace(0, len(s) - 1, 8)).astype(int)
            vl[sc] = {"caption": m.ask([Image.fromarray(s[0])], CAP, max_new=300),
                      "motion": m.ask([Image.fromarray(s[k]).resize((640, 360)) for k in ks], MOT, max_new=300)}
            json.dump(vl, open(vp, "w"), indent=1)
            print(sc, "|", vl[sc]["caption"][:100], "|", vl[sc]["motion"][:160], flush=True)
        for arm, te in ARMS.items():
            d = O / f"inputs_{arm}" / sc
            d.mkdir(parents=True, exist_ok=True)
            for f in ("none.mp4", "src.mp4"):
                if not (d / f).exists():
                    os.symlink(B / e["source_video"], d / f)
            (d / "prompt.txt").write_text(vl[sc]["motion" if arm == "Bm" else "caption"])
            json.dump({"pair": sc, "t_e": te, "frames": 96, "arm": f"r55b {arm}", "kind": "recon"}, open(d / "meta.json", "w"))


def root():
    import av
    from PIL import Image
    ER.mkdir(parents=True, exist_ok=True)
    for name in ("scenes", "thumbnails", "splits"):
        if not (ER / name).exists() and (B / name).exists():
            os.symlink(B / name, ER / name)
    m = json.load(open(B / "benchmark_manifest.json"))
    eds = []
    for sc, e in scenes().items():
        r = dict(e)
        r.update(case_id=e["source_case_id"], global_id=f"{sc}/{e['source_case_id']}", edited_video=e["source_video"],
                 edit_summary="reconstruction of the source clip")
        eds.append(r)
        ne = ER / "predictions/no_edit/videos" / sc / f"{r['case_id']}.mp4"
        if not ne.exists():
            ne.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(B / e["source_video"], ne)
        for arm in ARMS:
            p = O / f"h3_{arm}" / f"{sc}__f1_s42.npz"
            dst = ER / f"predictions/{arm}/videos" / sc / f"{r['case_id']}.mp4"
            if not p.exists() or dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            g = np.load(p)["gen"]
            with av.open(str(dst), "w") as c:
                stv = c.add_stream("libx264", rate=24)
                stv.width, stv.height, stv.pix_fmt = 1280, 720, "yuv420p"
                stv.options = {"crf": "18"}
                for f in g[:96]:
                    for pk in stv.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                        c.mux(pk)
                for pk in stv.encode():
                    c.mux(pk)
    m["edits"] = eds
    json.dump(m, open(ER / "benchmark_manifest.json", "w"), indent=1)
    for b in ["no_edit"] + list(ARMS):
        print(b, len(list((ER / "predictions" / b / "videos").rglob("*.mp4"))), flush=True)


def summary():
    import csv
    out = {}
    for b in ["no_edit"] + list(ARMS):
        p = ER / "predictions" / b / "metrics.csv"
        if not p.exists():
            continue
        te = {r["scene"]: float(r["traj_px"]) for r in csv.DictReader(open(p)) if r.get("traj_px")}
        out[b] = {"n": len(te), "mean_px": round(st.mean(te.values()), 1), "median_px": round(st.median(te.values()), 1),
                  "per_scene": te}
        print(b, out[b]["n"], out[b]["mean_px"], out[b]["median_px"], flush=True)
    json.dump(out, open(O / "recon.json", "w"), indent=1)


if __name__ == "__main__":
    {"inputs": inputs, "root": root, "summary": summary}[sys.argv[1]]()
