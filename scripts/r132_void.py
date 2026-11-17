"""Round 132: VOID on the round-73 moving-camera removals (42), seed 42, exactly as round 125 on set R (round-51 runner,
round-51 quadmask; the box follows the camera via each item's H.npy as in round 51). Prompt = the round-73 state line.
  prep / infer 42 / collect  -> runs/r73/void_in, void_out, void/r73_<it>__s42.npz"""
import json, sys
from pathlib import Path
R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r51_common as C  # noqa: E402
C.O = R / "runs/r73"
C.ROUNDS = {"r73": R / "runs/r73"}
C.SEEDS = (42,)
_items = C.items


def _with_state():
    cp = json.load(open(R / "runs/r73/caption.json"))
    return {k: dict(v, state="A handheld camera, moving slowly to follow the action, films the following scene. " + cp.get(v["item"], "").strip())
            for k, v in _items().items() if not v.get("dropped")}


C.items = _with_state
import r51_void as V  # noqa: E402
V.WI, V.WO = C.O / "void_in", C.O / "void_out"
if __name__ == "__main__":
    {"prep": V.prep, "infer": lambda: V.infer(int(sys.argv[2])), "collect": V.collect}[sys.argv[1]]()
