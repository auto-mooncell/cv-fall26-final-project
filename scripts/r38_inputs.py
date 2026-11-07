"""Round 39a inputs (no GPU): runs/r38/inputs_O/<N> (prompt = edited state line + my pre-registered expected outcome in
the predictor's style) and runs/r38/inputs_S/<N> (state line only), round-28 format. N3 is dropped (edit ghost). An item
is skipped until its none.mp4 exists (N5 is being redone); rerun to add it."""
import json
import os
import sys
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r38"
sys.path.insert(0, str(R / "scripts"))
import r38_run as RR  # noqa: E402

OUT = {
 "N1": "The blue ball keeps rolling to the left. The yellow tennis ball rolls into the heavy kettlebell, which does not move, and bounces back toward the camera or stops next to it.",
 "N2": "Nothing moves; the empty table stays still.",
 "N4": "The crumpled paper falls onto the bare wooden table, bounces slightly at most, and comes to rest on the table.",
 "N5": "The potato drops to the bottom of the empty glass and stops there; there is no water and no splash.",
 "N6": "The grey ball keeps rolling to the right and hits the rubber duck, pushing it to the right or knocking it over.",
 "N7": "The grey ball hits the small paper cup and knocks it over and away, then rolls on toward the duck.",
 "N8": "The ball falls onto the thick pillow, sinks in a little and stays on the pillow with almost no bounce.",
 "N9": "When the gripper releases the pink block, the blue block's unsupported right end tips down to the right and the blue block falls off the red block, and the pink block falls to the table with it.",
}

for n, (s, _, _, state, _) in RR.N.items():
    if n in RR.DROP or not (O / "edit" / n / "none.mp4").exists():
        continue
    for arm in ("O", "S"):
        d = O / f"inputs_{arm}" / n
        d.mkdir(parents=True, exist_ok=True)
        for f, src in (("none.mp4", O / "edit" / n / "none.mp4"), ("src.mp4", O / "src" / s / "src.mp4")):
            if not (d / f).exists():
                os.symlink(src.resolve(), d / f)
        (d / "prompt.txt").write_text(state + (" " + OUT[n] if arm == "O" else ""))
        json.dump({"pair": n, "t_e": 8, "frames": 96, "arm": f"r39a {arm}", "src_item": s}, open(d / "meta.json", "w"))
print("inputs done")
