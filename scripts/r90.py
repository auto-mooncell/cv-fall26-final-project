"""Round 90 (pre-registered in RESEARCH.md): H3 decides the motion itself. No predicted path: inside a region the model
generates (R100: from noise; R95: the INPUT injected at sigma 0.95), outside it everything is pinned to the condition.
  region: box around every source body that moves from t_e on (its tracked masks, frames >= t_e) plus the edited
          body, widened by 25 % of the box size on each side; frames < t_e empty (identical rule for every edit)
  condition (none.mp4): deletes -> the round-84 ROSE condition (target removed); SET -> the round-60 condition (source)
  prompt: deletes -> round-84 static post-deletion caption; SET -> round-85 static caption + the edit instruction
          without its "From frame N onwards," prefix
  inputs (CPU) -> runs/r90/inputs/<id>/{src.mp4 (= none.mp4, for R95), none.mp4, prompt.txt, meta.json}, zones/<id>.npz
  root ARM SEED BASE -> predictions/s2_<ARM>_s<SEED>"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
O = R / "runs/r90"
BM = R / "data/benchmarks/PCVE-RigidBench-full"


def edits():
    return {f"{e['scene']}__{e['case_id']}": e for e in json.load(open(BM / "benchmark_manifest.json"))["edits"]
            if e["edit_kind"] in ("DELETE", "SET")}


def inputs():
    import oracle_sprites as OS
    import tracks as TR
    orc = json.load(open(R / "runs/r77/oracle.json"))
    (O / "zones").mkdir(parents=True, exist_ok=True)
    rep = {}
    for i, e in edits().items():
        if e["edit_kind"] == "DELETE":
            d = next((R / "runs/r84/inputs_QZ" / i for _ in [0] if (R / "runs/r84/inputs_QZ" / i / "none.mp4").exists()), None)
            cap = R / "runs/r84/prompts" / f"{i}.txt"
            tgt = orc.get(i, {}).get("oracle")
        else:
            d = R / "runs/r60/inputs_QZ" / i
            cap = R / "runs/r85/prompts" / f"{i}.txt"
            tgt = None
        if d is None or not (d / "none.mp4").exists() or not cap.exists():
            rep[i] = "missing input"
            continue
        srcs = sorted(OS.CACHE.glob(f"{e['scene']}__SRC__{e['source_case_id']}__*.v2.npz"),
                      key=lambda f: -len({k.split('__')[0] for k in np.load(f).files}))
        st = TR.dedupe(OS.tracks(srcs[0]))
        T = len(next(iter(st.values()))["uv"])
        t_e = max(int(e.get("applies_from_frame") or 1) - 1, 0)
        m = np.zeros((360, 640), bool)
        for n, b in st.items():
            uv = TR.fill(TR._nan_uv(b))
            moves = np.nanmax(np.linalg.norm(uv[t_e:] - uv[t_e], axis=1)) > 4.0 if len(uv) > t_e else False
            if moves or n == tgt or (e["edit_kind"] == "SET" and e.get("object_id", "") in n):
                for t in range(t_e, T):
                    mk = b["mask"][t]
                    if mk.shape != (360, 640):
                        import cv2
                        mk = cv2.resize(mk.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
                    m |= mk
        z = np.zeros((96, 360, 640), bool)
        if m.any():
            ys, xs = np.nonzero(m)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            dx, dy = 0.25 * (x1 - x0 + 1), 0.25 * (y1 - y0 + 1)
            x0, x1 = int(max(0, x0 - dx)), int(min(640, x1 + dx + 1))
            y0, y1 = int(max(0, y0 - dy)), int(min(360, y1 + dy + 1))
            z[t_e:, y0:y1, x0:x1] = True
        np.savez_compressed(O / "zones" / f"{i}.npz", zone=np.packbits(z.reshape(-1)))
        o = O / "inputs" / i
        o.mkdir(parents=True, exist_ok=True)
        for g in ("none.mp4",):
            if not (o / g).exists():
                os.symlink(os.path.realpath(d / g), o / g)
        if not (o / "src.mp4").exists():
            os.symlink(os.path.realpath(d / "none.mp4"), o / "src.mp4")
        text = cap.read_text().strip()
        if e["edit_kind"] == "SET":
            ins = re.sub(r"^From frame \d+ onwards,\s*", "", e["prompts"]["quantitative"]["en"].strip())
            text = text + " " + ins[0].upper() + ins[1:]
        (o / "prompt.txt").write_text(text + "\n")
        meta = json.load(open(d / "meta.json"))
        meta["t_e"] = t_e
        meta["arm"] = "r90 region-only"
        json.dump(meta, open(o / "meta.json", "w"))
        rep[i] = {"zone_frac": round(float(z[t_e:].mean()), 3)}
    json.dump(rep, open(O / "inputs.json", "w"), indent=1)
    print("inputs", sum(1 for v in rep.values() if isinstance(v, dict)), "missing", sum(1 for v in rep.values() if not isinstance(v, dict)), flush=True)


def root(arm, seed, base):
    import av
    from PIL import Image
    for i, e in edits().items():
        p = O / f"h3_{arm}" / f"{i}__f1_s{seed}.npz"
        dst = R / f"runs/r55/eval_root/predictions/s2_{arm}_s{seed}/videos" / e["scene"] / f"{e['case_id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            old = R / f"runs/r55/eval_root/predictions/s2_{base}/videos" / e["scene"] / f"{e['case_id']}.mp4"
            if old.exists():
                os.symlink(os.path.realpath(old), dst)
            continue
        g = np.load(p)["gen"]
        with av.open(str(dst), "w") as c:
            s = c.add_stream("libx264", rate=24)
            s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"
            s.options = {"crf": "18"}
            for f in g[:96]:
                for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.fromarray(f).resize((1280, 720), Image.BICUBIC)), format="rgb24")):
                    c.mux(pk)
            for pk in s.encode():
                c.mux(pk)
    print("root", arm, seed, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "root":
        root(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        {"inputs": inputs}[sys.argv[1]]()
