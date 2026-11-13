"""Round 70: an ADD set with physical ground truth for the official PCVE-RigidBench harness.

Three sources of ADD cases, all scored by the unchanged harness (runs/r70/eval_root, its own benchmark_manifest.json):
  O7  the benchmark's own 7 ADD edits, copied verbatim.
  R22 every whole-clip DELETE edit, reversed: source = the DELETE case's rendered video + GT, edited = the scene's
      baseline video + GT. Adding the object back is an ADD whose physical answer is the simulator's baseline run.
      Partway DELETEs are not reversible (their source would hold the object until frame n) and are left out.
  G   new renders of ball_block with the authors' generator (runs/r70/gen, scripts/r70_render.sh): the source is a
      scene without the block, the edited case puts the block at a pre-registered place (runs/r70/gen_cases.json).

Case ids are prefixed r70 so the shared GT-track cache (third_party/.../gt_tracks_gsam2) never collides with the
benchmark's own entries. Prompts for R22 / G follow the benchmark's quantitative template ("From frame 1 onwards,
place <object> ...") with a relative position written from the GT frame-1 projection (nearest other object, the
dominant image direction); they never state the outcome.
  root            -> runs/r70/eval_root (O7 + R22 + every G case whose two renders exist)
  list            -> print the case table
Run with cosmos25 + cv (numpy only)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
BM = R / "data/benchmarks/PCVE-RigidBench-full"
HARNESS = R / "third_party/PCVE-RigidBench/eval"
O = R / "runs/r70"
ER = O / "eval_root"
GEN = O / "gen_renders"          # <case>/ball_block_impact.mp4 + ground_truth_transforms.json (renderer outputs)
sys.path.insert(0, str(HARNESS))
from metrics import traj_lib as TL  # noqa: E402


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src):
            return
        dst.unlink()
    os.symlink(src, dst)


def phrase(scene):
    p = HARNESS / "metrics/text_prompts" / f"{scene}.json"
    return json.load(open(p))["objects"] if p.exists() else {}


def relpos(base_gt, edit_gt, scene, new_en):
    """'place <new> <dir> <nearest other object>' from frame-1 projections (camera of the source clip)."""
    bo, eo = TL.normalise(base_gt), TL.normalise(edit_gt)
    added = TL.added_objects(bo, eo)
    if len(added) != 1:
        return None, added
    a = added[0]
    uv_a, _, _ = TL.projected_track(edit_gt, a, eo, camera_from=base_gt)
    names = phrase(scene)
    best = None
    for n in eo:
        if n == a or n not in bo:
            continue
        uv, _, _ = TL.projected_track(base_gt, n, bo)
        if not (np.isfinite(uv[0]).all() and np.isfinite(uv_a[0]).all()):
            continue
        d = uv_a[0] - uv[0]
        dist = float(np.hypot(*d))
        if best is None or dist < best[0]:
            best = (dist, n, d)
    if best is None:
        return f"From frame 1 onwards, place {new_en} in the scene.", added
    _, n, d = best
    other = "the " + names.get(n, n.replace("_", " "))
    if abs(d[0]) >= abs(d[1]):
        where = "to the right of" if d[0] > 0 else "to the left of"
    else:
        where = "in front of" if d[1] > 0 else "behind"
    return f"From frame 1 onwards, place {new_en} {where} {other}.", added


def names_en(m):
    out = {}
    for s in m.get("sources", []):
        for ob in s.get("editable_objects", []):
            out[(s["scene"], ob["object_id"])] = ob["en"]
    return out


def case_record(scene, case_id, src_case, src_video, edited_video, gt, obj_id, prompt_en, dsl, group, summary):
    return {"global_id": f"{scene}/{case_id}", "scene": scene, "case_id": case_id, "source_case_id": src_case,
            "source_video": src_video, "edited_video": edited_video, "duration_sec": 4.0,
            "prompts": {"quantitative": {"en": prompt_en, "zh": prompt_en}, "vague": {"en": prompt_en, "zh": prompt_en}},
            "edit_dsl": dsl, "edit_kind": "ADD", "object_id": obj_id, "property": "presence",
            "outcome_type": "object_added", "applies_from_frame": 1, "timing": "whole_clip",
            "physics_diff": {obj_id: {"from": "absent", "to": "present"}}, "edit_summary": summary,
            "ground_truth": gt, "r70_group": group}


def root():
    m = json.load(open(BM / "benchmark_manifest.json"))
    en = names_en(m)
    edits = []
    # every benchmark case dir is linked under the same relative path
    for d in (BM / "scenes").glob("*/cases/*"):
        link(d, ER / "scenes" / d.parent.parent.name / "cases" / d.name)
    for e in m["edits"]:
        if e["edit_kind"] == "ADD":
            edits.append(dict(e, r70_group="O7"))
    for e in m["edits"]:
        if e["edit_kind"] != "DELETE" or e["timing"] != "whole_clip":
            continue
        sc, cid = e["scene"], f"r70add_{e['case_id']}"
        base = e["source_case_id"]
        d = ER / "scenes" / sc / "cases" / cid
        d.mkdir(parents=True, exist_ok=True)
        for f in ("video.mp4", "ground_truth_transforms.json"):
            link(BM / "scenes" / sc / "cases" / base / f, d / f)
        base_gt = TL.load_gt(BM / e["ground_truth"])                       # reversed source = the DELETE render
        edit_gt = TL.load_gt(BM / "scenes" / sc / "cases" / base / "ground_truth_transforms.json")
        obj_en = en.get((sc, e["object_id"]), "the " + e["object_id"].replace("_", " "))
        p, added = relpos(base_gt, edit_gt, sc, obj_en)
        if p is None:
            print("SKIP", sc, cid, "added objects", added, flush=True)
            continue
        edits.append(case_record(sc, cid, e["case_id"], e["edited_video"],
                                 f"scenes/{sc}/cases/{cid}/video.mp4", f"scenes/{sc}/cases/{cid}/ground_truth_transforms.json",
                                 e["object_id"], p, f"ADD {e['object_id']} (reverse of {e['dsl'] if 'dsl' in e else e['edit_dsl']})",
                                 "R22", f"Reverse of {e['case_id']}: {e['edit_summary']}"))
    gc = json.load(open(O / "gen_cases.json")) if (O / "gen_cases.json").exists() else {"cases": []}
    for c in gc["cases"]:
        src, dst = GEN / c["source"], GEN / c["case_id"]
        if not ((src / "ball_block_impact.mp4").exists() and (dst / "ball_block_impact.mp4").exists()):
            continue
        sc = "ball_block"
        for k, g in ((c["source"], src), (c["case_id"], dst)):
            d = ER / "scenes" / sc / "cases" / k
            d.mkdir(parents=True, exist_ok=True)
            link(g / "ball_block_impact.mp4", d / "video.mp4")
            link(g / "ground_truth_transforms.json", d / "ground_truth_transforms.json")
        base_gt = TL.load_gt(src / "ground_truth_transforms.json")
        edit_gt = TL.load_gt(dst / "ground_truth_transforms.json")
        p, added = relpos(base_gt, edit_gt, sc, "the wooden block")
        if p is None:
            print("SKIP", c["case_id"], added, flush=True)
            continue
        edits.append(case_record(sc, c["case_id"], c["source"], f"scenes/{sc}/cases/{c['source']}/video.mp4",
                                 f"scenes/{sc}/cases/{c['case_id']}/video.mp4",
                                 f"scenes/{sc}/cases/{c['case_id']}/ground_truth_transforms.json",
                                 "wood_block", p, f"ADD wood_block AT {c['block_location']} YAW {c.get('block_yaw_deg', 0)}",
                                 "G", c.get("note", "")))
    srcs = [s for s in m["sources"]]
    man = {k: v for k, v in m.items() if k not in ("edits", "counts")}
    man["benchmark_name"] = "PCVE-RigidBench r70 ADD set"
    man["sources"] = srcs
    man["edits"] = edits
    man["counts"] = {g: sum(e["r70_group"] == g for e in edits) for g in ("O7", "R22", "G")}
    json.dump(man, open(ER / "benchmark_manifest.json", "w"), indent=1)
    for e in edits:
        print(e["r70_group"], e["global_id"], "|", e["prompts"]["quantitative"]["en"], flush=True)
    print("counts", man["counts"], flush=True)


if __name__ == "__main__":
    {"root": root}[sys.argv[1]]()
