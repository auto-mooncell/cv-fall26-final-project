"""Round 93 (gap 1 of round 91e): four deletes never reached the pipeline because the target had no usable source
track (oracle pairing found no unpaired track): the wood block's track is zeroed by the 3 %-of-frame rule (restored when the resolver mask overlaps it, IoU > 0.3), the apple is
not tracked at the edit frame, the middle mallet pairs ambiguously. The target identity comes from the instruction
instead: the round-75 resolver mask (GroundingDINO box of the named object + SAM 2, source video only, no GT).
  extra (CPU) -> runs/r93/extra/<source track file>.npz (target track rebuilt from the r75 mask: mask 640x360,
                 centroid uv 1280x720, area), runs/r93/oracle.json (= r77 oracle + the four targets)
  With R93_EXTRA=1 oracle_sprites.tracks() replaces / adds these tracks, and R77_ORACLE points r80 / r91 at the
  extended oracle; every later stage (ROSE condition, VLM keyframes and plan, paths, proxy, render) is unchanged."""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r93"
IDS = ["air_hockey_chain__edit_remove_middle_mallet", "ball_block__edit_remove_block",
       "ball_block__edit_remove_block_after_impact", "picnic_apple_ball__edit_remove_apple"]


def extra():
    import cv2
    import oracle_sprites as OS
    import r60
    import tracks as TR
    man = r60.manifest()
    orc = json.load(open(R / "runs/r77/oracle.json"))
    (O / "extra").mkdir(parents=True, exist_ok=True)
    per_file = {}
    for i in IDS:
        e = man[i]
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        z = np.load(R / "runs/r75/masks" / f"{i}.npz")
        m = np.unpackbits(z["m"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
        # the source track files r60.load (GT key) and r77b / r80 (most bodies) would pick
        gts = sorted(OS.CACHE.glob(f"{e['scene']}__{e['case_id']}__*.v2.npz"))
        key = gts[0].name.split("__")[-1] if gts else None
        files = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                       key=lambda f: -len({k.split('__')[0] for k in np.load(f).files}))
        pick = {files[0].name}
        if key and (OS.CACHE / f"{e['scene']}__SRC__{e['source_case_id']}__{key}").exists():
            pick.add(f"{e['scene']}__SRC__{e['source_case_id']}__{key}")
        st = TR.dedupe(OS.tracks(files[0]))
        T = len(next(iter(st.values()))["uv"])
        # name: the source track the r75 mask covers at t_e (IoU > 0.3), else the instruction's object word
        best, biou = None, 0.0
        for n, b in st.items():
            mk = cv2.resize(b["mask"][t_e].astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
            iou = (mk & m[t_e]).sum() / max((mk | m[t_e]).sum(), 1)
            if iou > biou:
                best, biou = n, float(iou)
        name = best if biou > 0.3 else {"picnic_apple_ball__edit_remove_apple": "apple"}[i]
        nz = [t for t in range(min(T, len(m))) if m[t].any()]
        mm = np.zeros((T, 360, 640), bool)
        uv = np.full((T, 2), np.nan, np.float32)
        area = np.zeros(T)
        if biou > 0.3:  # the resolver found a tracked body: keep its own track (the r75 mask can be partial: the
            b = st[best]  # wood block's covers only its lower half), restoring the area the 3 %-rule zeroed
            mm[:] = b["mask"][:T]
            uv[:] = b["uv"][:T]
            area[:] = mm.reshape(T, -1).sum(1) * 4.0
        else:
            for t in range(T):
                q = min(nz, key=lambda s: abs(s - t))  # frames the resolver left empty: nearest resolved frame
                ys, xs = np.nonzero(m[q])
                uv[t] = (xs.mean(), ys.mean())
                area[t] = len(xs)
                mm[t] = cv2.resize(m[q].astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        for f in pick:
            if f in per_file and name in per_file[f]:
                print("  shared source file", f, name, "kept from", per_file[f][name]["case"], flush=True)
                continue
            per_file.setdefault(f, {})[name] = {"uv": uv, "area": area, "mask": mm, "case": i}
        orc[i] = {"oracle": name, "why": f"r93: r75 resolver mask, IoU with source track {best} = {biou:.2f}",
                  "uv_te": [float(uv[t_e][0]), float(uv[t_e][1])]}
        print(i, name, "iou", round(biou, 2), "files", sorted(pick), "resolved frames", len(nz), "uv_te", uv[t_e].round(), flush=True)
    for f, tr in per_file.items():
        d = {}
        for n, b in tr.items():
            d[f"{n}__uv"] = b["uv"]
            d[f"{n}__area"] = b["area"]
            d[f"{n}__mask"] = np.packbits(b["mask"].reshape(len(b["mask"]), -1), axis=-1)
        np.savez_compressed(O / "extra" / f, **d)
    json.dump(orc, open(O / "oracle.json", "w"), indent=1)


def capframes():
    """(cosmos25) condition frame t_e + 8 (ROSE, target removed: runs/r80/R0w) -> runs/r93/frames/<id>.jpg for the
    round-84 captioner (R84_OUT=runs/r93)"""
    import av
    import r60
    from PIL import Image
    man = r60.manifest()
    (O / "frames").mkdir(parents=True, exist_ok=True)
    for i in IDS:
        t_e = max(int(man[i].get("applies_from_frame") or 1) - 1, 0)
        with av.open(str(R / "runs/r80/R0w" / f"{i}.mp4")) as c:
            fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        Image.fromarray(fr[min(t_e + 8, len(fr) - 1)]).save(O / "frames" / f"{i}.jpg", quality=95)
    print("capframes", len(list((O / "frames").glob("*.jpg"))), flush=True)


if __name__ == "__main__":
    {"extra": extra, "capframes": capframes}[sys.argv[1]]()
