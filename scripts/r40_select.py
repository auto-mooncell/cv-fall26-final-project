"""Round 40 candidate selection (no GPU, login node): Perception Test launch clips (data/real_ptest, CC BY 4.0, static
camera, 711 clips) where, after the hand releases the object, it
  hit:  reaches a static object 0.27-2 s after the switch (remove-obstacle candidates), or
  free: travels >= 200 px for 2.5 s without touching any static object (insert-obstacle candidates).
Switch ts = t_launch[1] + 3 (source frames, 30 fps), moving at >= 3 px / frame. One clip per source video.
Uses track centres (1280x720 px) and the static objects' seed boxes. -> runs/r40/cands.json, runs/r40/cand_hit_<k>.jpg,
runs/r40/cand_free_<k>.jpg (frames ts, ts+15, ts+30, ts+45, ts+60 of the source clip, static boxes drawn, hit box red)."""
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
D = R / "data/real_ptest"
O = R / "runs/r40"


def dist_box(p, b, pad=0.0):
    dx = max(b[0] - pad - p[0], 0, p[0] - b[2] - pad)
    dy = max(b[1] - pad - p[1], 0, p[1] - b[3] - pad)
    return math.hypot(dx, dy)


def main():
    clips = json.load(open(D / "manifest.json"))["clips"]
    hits, free, seen = [], [], set()
    for c in clips:
        vid = c["id"].rsplit("_", 1)[0]
        ts = c["t_launch"][1] + 3
        if ts - 10 < 0 or c["num_frames"] < ts - 10 + 80:  # >= 2.3 s of real future; the H3 window holds the last frame after it
            continue
        tr = np.load(D / "tracks_v3" / f"{c['id']}.npz")
        uv, ar = tr["moving_0__uv"], tr["moving_0__area"]
        if np.isnan(uv[ts]).any() or np.isnan(uv[ts + 4]).any():
            continue
        v = np.linalg.norm(uv[ts + 4] - uv[ts]) / 4
        if v < 3:
            continue
        r = math.sqrt(max(ar[ts], 1) / math.pi)
        statics = [s for s in c["seeds"] if not s.get("launched")]
        hit = None
        for f in range(ts + 6, min(ts + 80, len(uv))):
            if np.isnan(uv[f]).any():
                continue
            for s in statics:
                if dist_box(uv[f], s["box"]) <= 0.8 * r:
                    hit = (f, s)
                    break
            if hit:
                break
        ok_uv = [f for f in range(ts, min(ts + 70, len(uv))) if not np.isnan(uv[f]).any()]
        travel = float(np.linalg.norm(uv[ok_uv[-1]] - uv[ts])) if ok_uv else 0.0
        rec = {"id": c["id"], "clip": c["clip"], "ts": ts, "speed": round(float(v), 1), "r": round(r), "moving": c["moving_objects"],
               "statics": [(s["name"], s["label"], [round(x) for x in s["box"]]) for s in statics]}
        if hit and 8 <= hit[0] - ts <= 60 and vid not in seen:
            s = hit[1]
            moved = float(np.linalg.norm(tr[s["name"] + "__uv"][min(hit[0] + 20, len(uv) - 1)] - tr[s["name"] + "__uv"][hit[0]]))
            rec.update(kind="hit", t_hit=hit[0], hit=s["name"], hit_label=s["label"], hit_box=[round(x) for x in s["box"]],
                       hit_moved=round(moved))
            hits.append(rec)
            seen.add(vid)
        elif not hit and travel >= 200 and vid not in seen:
            rec.update(kind="free", travel=round(travel))
            free.append(rec)
            seen.add(vid)
    json.dump({"hit": hits, "free": free}, open(O / "cands.json", "w"), indent=1)
    print("hit", len(hits), "free", len(free))
    for kind, lst in (("hit", hits), ("free", free)):
        lst = sorted(lst, key=lambda x: -x["speed"])[:48 if kind == "hit" else 32]  # sheets: the faster ones only
        rows = []
        for rec in lst:
            with av.open(str(D / rec["clip"])) as f:
                fr = [x.to_ndarray(format="rgb24") for x in f.decode(video=0)]
            tiles = []
            for k in (0, 15, 30, 45, 60):
                im = Image.fromarray(fr[min(rec["ts"] + k, len(fr) - 1)])
                dr = ImageDraw.Draw(im)
                for n, lab, b in rec["statics"]:
                    dr.rectangle(b, outline=(255, 0, 0) if n == rec.get("hit") else (0, 255, 255), width=4)
                    dr.text((b[0] + 4, b[1] + 4), lab, fill=(255, 255, 0))
                tiles.append(np.asarray(im.resize((384, 216))))
            row = Image.fromarray(np.concatenate(tiles, 1))
            ImageDraw.Draw(row).rectangle([0, 0, 600, 16], fill=(0, 0, 0))
            ImageDraw.Draw(row).text((3, 2), f"{rec['id']} {rec['moving']} v{rec['speed']} "
                                     + (f"hit {rec['hit_label']} at +{rec['t_hit'] - rec['ts']} moved {rec['hit_moved']}"
                                        if kind == "hit" else f"travel {rec['travel']}"), fill=(255, 255, 0))
            rows.append(np.asarray(row))
        for k in range(0, len(rows), 8):
            Image.fromarray(np.concatenate(rows[k:k + 8], 0)).save(O / f"cand_{kind}_{k // 8}.jpg", quality=80)


if __name__ == "__main__":
    main()
