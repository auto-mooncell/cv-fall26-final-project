"""Round 66 diagnosis (not a pre-registered arm): do the S scribbles on the domino pilot come from injecting a 432p
(blurry) video? Two inputs with the pilot's zone, cond and caption, but the SOURCE injected instead of V:
  diag_srcsharp  source at 720p (sharp)
  diag_srcblur   source downsampled to 768x432 and back to 720p (VPE's resolution)
Rendered by r66_render.py like S85 / S95."""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/path/to/project/scripts")
import r66

O = r66.O
p = "pilot_dom_rm2_f19"
S, _, fps = r66.load_pair(r66.ITEMS[p])
for name, v in (("diag_srcsharp", r66.rs(S, 1280, 720)), ("diag_srcblur", r66.rs(r66.rs(S, 768, 432), 1280, 720))):
    o = O / "inputs" / name
    o.mkdir(parents=True, exist_ok=True)
    for f in ("none.mp4", "prompt.txt", "meta.json"):
        shutil.copy(O / "inputs" / p / f, o / f)
    r66.write(o / "src.mp4", v, fps)
    shutil.copy(O / "zones" / f"{p}.npz", O / "zones" / f"{name}.npz")
    print(name, "ok", flush=True)
