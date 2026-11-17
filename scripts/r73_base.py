"""Round 73 baselines (r69_rm_base.py pointed at runs/r73, ids r73_<item>). Round 69 set R baselines and tracks: the round-51/57/64 runners unchanged, with r51_common pointed at runs/r69/rm
(item ids r69_<item>, seed 42 only). Usage: python r69_rm_base.py track|minimax|effecterase|kiwi
  track        (PCVE eval env)  r51_track.py orig  -> runs/r69/rm/tracks/orig/r69_<it>__s0.npz (the removed object)
  minimax      (cosmos25 + cv)  r57_minimax.py     -> runs/r69/rm/minimax/r69_<it>__s42.npz
  effecterase  (cosmos25 + EE)  r64_effecterase.py -> runs/r69/rm/effecterase/...
  kiwi         (cosmos25 + kiwi) r51_kiwi.py       -> runs/r69/rm/kiwi/..."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

C.O = C.R / "runs/r73"
C.ROUNDS = {"r73": C.R / "runs/r73"}
C.SEEDS = tuple(int(x) for x in __import__("os").environ.get("R73_SEEDS", "42").split())  # 11-16: seeds 2 / 3 via R73_SEEDS
_items = C.items
C.items = lambda: {k: v for k, v in _items().items() if not v.get("dropped")}

if __name__ == "__main__":
    m = sys.argv[1]
    script = {"track": "r51_track.py", "minimax": "r57_minimax.py", "effecterase": "r64_effecterase.py",
              "kiwi": "r51_kiwi.py", "rose": "r67_rose.py"}[m]
    sys.argv = [script] + (["orig"] if m == "track" else [])
    runpy.run_path(str(Path(__file__).parent / script), run_name="__main__")
