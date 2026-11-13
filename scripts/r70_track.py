"""Round 70 track-space arms and the Copy null on the r70 ADD set (no generator).
  C          paste_only: the inserted object cut from GT frame t_e (changed pixels, src/eval_pcve_paste.build_paste) and
             held static; everything else is the source. The cheapest add and the PES-0 reference for the movers.
  trk_phys   src/track_physics2d.py (rounds 3-19 image-plane physics; the inserted object is a free disc at rest).
  trk_d4g_s<k>  the round-4 learned ADD base D4g (runs/track_model/d4g_s{0,1,2}; 3 training seeds = the 3 'seeds').
Tracks are composited over a clean plate (src/tracks.render) -> runs/r70/eval_root/predictions/<arm>/videos.
Track-PES (no tracker on the prediction) -> runs/r70/track.json. Inputs = the source's cached GroundedSAM2 tracks and
the pasted object's mask, as in rounds 3-19; the GT tracks are labels only.
Run with cosmos25 + cv (GPU optional)."""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "src"))
import eval_pcve_paste as E  # noqa: E402

E.EVAL = R / "runs/r70/eval_root"
import track_physics2d as P  # noqa: E402
import tracks as TR  # noqa: E402

O = R / "runs/r70"


def main():
    import track_model as M
    nets = {f"trk_d4g_s{k}": M.load(R / f"runs/track_model/d4g_s{k}/model.pt") for k in range(3)}
    man = json.load(open(E.EVAL / "benchmark_manifest.json"))
    out = json.load(open(O / "track.json")) if (O / "track.json").exists() else {}
    ex = json.load(open(O / "excluded.json")) if (O / "excluded.json").exists() else {}
    for e in man["edits"]:
        gid = e["global_id"]
        if gid in ex:
            continue
        arms = ["C", "trk_phys", *nets]
        vids = {a: E.EVAL / "predictions" / a / "videos" / e["scene"] / f"{e['case_id']}.mp4" for a in arms}
        if gid in out and all(v.exists() for v in vids.values()):
            continue
        try:
            case = TR.load_case(e)
        except StopIteration:
            print("no tracks", gid, flush=True)
            continue
        T, t_e = case["T"], case["t_e"]
        preds = {"null": TR.null_prediction(case), "trk_phys": P.predict(case["inputs"], t_e, T)}
        for a, net in nets.items():
            preds[a] = M.predict(net, case["inputs"], t_e, T, case["W"], case["H"])
        row = {"group": e.get("r70_group"), "scene": e["scene"]}
        for a, p in preds.items():
            row[f"{a}_track_pes"] = round(TR.track_pes(p, case), 3)
            row[f"{a}_te_px"] = round(TR.track_error(p, case) * case["W"], 2)
        out[gid] = row
        E.write(vids["C"], case["paste"])
        for a in arms[1:]:
            E.write(vids[a], TR.render(case, preds[a]))
        json.dump(out, open(O / "track.json", "w"), indent=1)
        print(gid, row, flush=True)
    for a in ["trk_phys", *nets]:
        v = [r[f"{a}_track_pes"] for r in out.values()]
        print(a, "track-PES mean", round(float(np.mean(v)), 3), "n", len(v), flush=True)


if __name__ == "__main__":
    main()
