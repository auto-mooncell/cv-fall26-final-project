"""Round 146 (E6, pre-registered d6ffb82): set R baselines at seeds 2 and 3 with the round-51/57/64/67 runners unchanged
(r69_rm_base setup, seeds (2, 3)) -> runs/r146/<method>/r69_<it>__s<seed>.npz. VOID: run_void seeds via r125_void infer.
Usage: python r146.py rose|effecterase|kiwi|minimax"""
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

C.O = C.R / "runs/r146"
C.ROUNDS = {"r69": C.R / "runs/r69/rm"}
C.SEEDS = (2, 3)
_items = C.items
C.items = lambda: {k: v for k, v in _items().items() if not v.get("dropped")}

if __name__ == "__main__":
    m = sys.argv[1]
    script = {"rose": "r67_rose.py", "effecterase": "r64_effecterase.py", "kiwi": "r51_kiwi.py", "minimax": "r57_minimax.py"}[m]
    sys.argv = [script]
    runpy.run_path(str(Path(__file__).parent / script), run_name="__main__")
