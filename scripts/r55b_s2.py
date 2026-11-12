"""Round 55b stage 2 inputs (the ladder on PCVE-RigidBench's edits). This file builds arm B, which every rung needs
whatever the stage-1 gate says: the round-55 L input (same none.mp4 / src.mp4 / layer text / t_e, f1 feeding) with the
scene caption rewritten at the 300-token limit and round 55b's 1-3 sentence caption request. The caption describes the
frame H3 is given at t_e (the edited frame for ADD / DELETE, the source frame 0 otherwise), as in round 55's amendment 3.
  inputs_B  (cosmos25 + cv)  -> runs/r55b/vlm_s2.json, runs/r55b/s2/inputs_B/<id>/{none.mp4, src.mp4, prompt.txt, meta.json}
Rendering (8-step distilled H3, seeds 42 / 2 / 3, per round 59): runs/r55b/pool_s2B."""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
L = R / "runs/r55/inputs_L"
O = R / "runs/r55b"
sys.path.insert(0, str(R / "scripts"))
CAP = ("Describe this scene for a video generator in 1-3 plain sentences: the setting and every object with its colour and "
       "position. Do not describe motion or the camera.")


def frame(p, k):
    import av
    with av.open(str(p)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i == k:
                return f.to_ndarray(format="rgb24")
    raise IndexError(k)


def inputs_B():
    from PIL import Image
    import r31_predict as P
    old = json.load(open(R / "runs/r55/vlm.json"))
    vp = O / "vlm_s2.json"
    vl = json.load(open(vp)) if vp.exists() else {}
    m = None
    for d in sorted(L.iterdir()):
        i = d.name
        meta = json.load(open(d / "meta.json"))
        te = meta["t_e"]
        if i not in vl:
            if m is None:
                m = P.VLM("qwen3vl")
            f = frame(d / "none.mp4", te if meta["kind"] in ("ADD", "DELETE") else 0)
            vl[i] = {"caption": m.ask([Image.fromarray(f)], CAP, max_new=300)}
            json.dump(vl, open(vp, "w"), indent=1)
            print(i, "|", vl[i]["caption"][:120], flush=True)
        o = O / "s2/inputs_B" / i
        o.mkdir(parents=True, exist_ok=True)
        for fn in ("none.mp4", "src.mp4"):
            if not (o / fn).exists():
                os.symlink(d / fn, o / fn)
        (o / "prompt.txt").write_text(vl[i]["caption"].strip() + " " + old[i]["layer"].strip())
        json.dump(dict(meta, arm="r55b s2 B"), open(o / "meta.json", "w"))
    print("inputs_B", len(list((O / "s2/inputs_B").iterdir())), flush=True)


BM = R / "data/benchmarks/PCVE-RigidBench-full"


def divergence(e):
    """0-based first frame where the edited case's ground truth departs from what P pins: an object present in both cases
    whose world translation differs from the baseline's by > 1e-3, an object absent from the baseline (added) whose
    translation differs from its own first present frame. Objects absent from the edited case are skipped. 96 if none."""
    g = json.load(open(BM / e["ground_truth"]))["frames"]
    b = json.load(open(BM / "scenes" / e["scene"] / "cases" / e["source_case_id"] / "ground_truth_transforms.json"))["frames"]
    def objs(f):
        """{object: translation} for present objects; nested ({obj: {present, matrix_world}}) or flat
        ({obj}_present / {obj}_matrix_world) schema; the camera is excluded."""
        out = {}
        for key, v in f.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):   # list schema: stones / dominoes / dice
                for j, o in enumerate(v):
                    if isinstance(o, dict) and o.get("present", True) and np.ndim(o.get("matrix_world")) == 2:
                        out[o.get("name", f"{key}_{j}")] = np.array(o["matrix_world"])[:3, 3]
            elif isinstance(v, dict) and "matrix_world" in v:
                if v.get("present", True):
                    out[key] = np.array(v["matrix_world"])[:3, 3]
            elif key.endswith("_matrix_world") and not key.startswith("camera"):
                name = key[: -len("_matrix_world")]
                if f.get(f"{name}_present", True):
                    out[name] = np.array(v)[:3, 3]
        return out

    first = {}
    for k, (fe, fb) in enumerate(zip(g, b)):
        ob_all = objs(fb)
        for name, te in objs(fe).items():   # objects absent in the edited case (removed) are skipped
            ob = ob_all.get(name)
            if ob is not None:
                if np.abs(te - ob).max() > 1e-3:
                    return k
            else:                  # added object: compare with its own first present frame
                if name not in first:
                    first[name] = te
                elif np.abs(te - first[name]).max() > 1e-3:
                    return k
    return 96


def inputs_P():
    m = json.load(open(BM / "benchmark_manifest.json"))
    ed = {f"{e['scene']}__{e['case_id']}": e for e in m["edits"]}
    rows = {}
    for d in sorted((O / "s2/inputs_B").iterdir()):
        i = d.name
        meta = json.load(open(d / "meta.json"))
        k = divergence(ed[i])
        te = int(min(95, max(meta["t_e"], k - 1)))
        rows[i] = {"t_e": meta["t_e"], "divergence": k, "t_e_P": te, "kind": meta["kind"]}
        o = O / "s2/inputs_P" / i
        o.mkdir(parents=True, exist_ok=True)
        for fn in ("none.mp4", "src.mp4", "prompt.txt"):
            if not (o / fn).exists():
                os.symlink(d / fn, o / fn)
        json.dump(dict(meta, t_e=te, arm="r55b s2 P (oracle divergence)"), open(o / "meta.json", "w"))
    json.dump(rows, open(O / "s2/divergence.json", "w"), indent=1)
    ks = [r["t_e_P"] for r in rows.values()]
    print("inputs_P", len(rows), "t_e_P median", int(np.median(ks)), "min", min(ks), "max", max(ks),
          "full-clip pins", sum(k >= 95 for k in ks), flush=True)


if __name__ == "__main__":
    {"inputs_B": inputs_B, "inputs_P": inputs_P}[sys.argv[1]]()
