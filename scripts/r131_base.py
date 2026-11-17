"""Round 131 baselines on the on-path insertion set: the round-51 runners unchanged with r51_common pointed at runs/r131
(ids r131_<item>, seed 42). Kiwi-Edit gets the instruction ("Add a second ...") and the added object's crop; VACE-14B gets
the edit region mask, the crop and the edited scene's state line (round-69 caption + one sentence naming the added object,
no consequence). Usage: python r131_base.py kiwi|vace"""
import json, runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402
C.O = C.R / "runs/r131"
C.ROUNDS = {"r131": C.R / "runs/r131"}
C.SEEDS = (42,)
_items = C.items
cap = json.load(open(C.R / "runs/r69/rm/caption.json"))


def items():
    out = {}
    for k, v in _items().items():
        src_it = v.get("from", "")
        out[k] = dict(v, state="A fixed camera films the following scene. " + cap.get(src_it, "").strip()
                      + f" {v['obj'][0].upper() + v['obj'][1:]} also stands in the path of the {v['mover']}.")
    return out


C.items = items
if __name__ == "__main__":
    script = {"kiwi": "r51_kiwi.py", "vace": "r51_vace.py"}[sys.argv[1]]
    sys.argv = [script]
    runpy.run_path(str(Path(__file__).parent / script), run_name="__main__")
