"""Round 125: VOID (netflix/void-model pass 1, round-51 runner and settings unchanged) on round-69 set R (64 fixed-camera
removals), seed 42, as a fifth main-table baseline. Quadmask exactly as round 51: 0 = the removed
object's SAM 2 track dilated 15 px, 127 = the key object's path + the vacated box dilated 25 px, 255 = keep. Prompt = the
state line round 120's S arm uses (round 51 also gave VOID the state line).
  prep (cosmos25 + cv)  -> runs/r125/void_in ; infer (VOID env) -> runs/r125/void_out/s42 ; collect -> runs/r125/void/"""
import sys
from pathlib import Path

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r51_common as C  # noqa: E402

C.O = R / "runs/r125"
C.ROUNDS = {"r69": R / "runs/r69/rm"}
C.SEEDS = (42,)
_items = C.items


def _with_state():
    import json
    cp = json.load(open(R / "runs/r69/rm/caption.json"))
    out = {}
    for k, v in _items().items():
        if v.get("dropped"):
            continue
        out[k] = dict(v, state="A fixed camera films the following scene. " + cp.get(v["item"], "").strip())
    return out


C.items = _with_state
import r51_void as V  # noqa: E402

V.WI, V.WO = C.O / "void_in", C.O / "void_out"

if __name__ == "__main__":
    {"prep": V.prep, "infer": lambda: V.infer(int(sys.argv[2])), "collect": V.collect}[sys.argv[1]]()
