"""Round 70 G cases (written before any render or method output): ball_block with the block added at fixed places.
Side-impact source = runs/r70/gen_renders/src_side (block_active 0, seed 5107, as the benchmark's edit_remove_block);
drop source = runs/r70/gen_renders/src_drop (drop_onto_block, block_active 0). Every edited case uses its source's seed,
so source and edit differ only by the block. Writes runs/r70/gen_cases.json and runs/r70/gen_renders/<id>/ov.json.
The 10 screened side-impact places + 3 reserve side places declared with the screen's results + the 3 drop places whose
ball paths differ (the 4 drop places where the ball lands on top and rests are one outcome; one is kept)."""
import json
from pathlib import Path

O = Path("/path/to/project/runs/r70")
SIDE = [(-1.6, -0.02, 0), (-0.7, -0.02, 0), (1.1, -0.02, 0), (0.23, 0.40, 0), (0.23, -0.55, 0), (0.23, -0.02, 35),
        (-0.7, 0.35, -30), (1.1, -0.45, 20), (-1.6, 0.45, 45), (0.23, -0.02, 90),
        (-1.6, -0.40, 0), (1.1, 0.30, -45), (-0.7, -0.02, 60)]
DROP = [(0.23, -0.02, 0), (0.23, 0.30, 0), (0.23, -0.34, 0)]


def tag(v):
    return str(v).replace("-", "m").replace(".", "p")


def main():
    cases, jobs = [], []
    jobs.append({"id": "src_side", "seed": 5107, "motion": "side_impact", "ov": {"physics": {"block_active": [0]}}})
    jobs.append({"id": "src_drop", "seed": 5300, "motion": "drop_onto_block", "ov": {"physics": {"block_active": [0]}}})
    for motion, src, seed, lst in (("side_impact", "src_side", 5107, SIDE), ("drop_onto_block", "src_drop", 5300, DROP)):
        for x, y, yaw in lst:
            cid = f"r70g_{'side' if motion == 'side_impact' else 'drop'}_x{tag(x)}_y{tag(y)}_yaw{tag(yaw)}"
            ov = {"physics": {"block_active": [1], "block_location": [x, y, 0.35], "block_yaw_deg": float(yaw)}}
            jobs.append({"id": cid, "seed": seed, "motion": motion, "ov": ov})
            cases.append({"case_id": cid, "source": src, "motion": motion, "block_location": [x, y, 0.35],
                          "block_yaw_deg": yaw, "note": f"{motion}: wooden block added at ({x}, {y}), yaw {yaw}"})
    for j in jobs:
        d = O / "gen_renders" / j["id"]
        d.mkdir(parents=True, exist_ok=True)
        json.dump(j["ov"], open(d / "ov.json", "w"))
    json.dump({"cases": cases, "jobs": jobs}, open(O / "gen_cases.json", "w"), indent=1)
    print(len(jobs), "renders,", len(cases), "cases")


if __name__ == "__main__":
    main()
