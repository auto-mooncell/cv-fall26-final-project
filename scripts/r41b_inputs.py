"""Round 41b inputs (no GPU): PF2 arm for the 10 home items (W1-W7 from runs/r40, W8/W10/W11 from runs/r41): prompt =
state line + cleaned PF2 text -> runs/r41/inputs_PF2/<W>. For the 3 fresh items also inputs_S (state only) and inputs_O
(state + pre-registered expected outcome)."""
import json
import os
import sys
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r41"
sys.path.insert(0, str(R / "scripts"))
import r39b_inputs as C  # noqa: E402
import r40_run as R40  # noqa: E402
import r41_run as R41  # noqa: E402

pr = json.load(open(O / "pred.json"))
items = {}
for w, (clip, _, _, state, _, exp) in R40.W.items():
    items[w] = (R40.O / "edit" / w / "none.mp4", R40.O / "src" / clip / "src.mp4", state, exp, False)
for w, (clip, _, _, state, _, exp) in R41.FRESH.items():
    items[w] = (O / "edit" / w / "none.mp4", O / "src" / clip / "src.mp4", state, exp, True)
for w, (ed, src, state, exp, fresh) in items.items():
    arms = {"PF2": " " + C.clean(pr[w]["PF2"])}
    if fresh:
        arms.update(S="", O=" " + exp)
    for arm, tail in arms.items():
        d = O / f"inputs_{arm}" / w
        d.mkdir(parents=True, exist_ok=True)
        for fn, p in (("none.mp4", ed), ("src.mp4", src)):
            if not (d / fn).exists():
                os.symlink(Path(p).resolve(), d / fn)
        (d / "prompt.txt").write_text(state + tail)
        json.dump({"pair": w, "t_e": 8, "frames": 96, "arm": f"r41b {arm}"}, open(d / "meta.json", "w"))
print("inputs done", len(items))
