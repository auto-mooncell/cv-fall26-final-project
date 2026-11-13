"""Round 69 set A: the round-58g CF route unchanged (r58g_fg det / seg, r58g_cf), pointed at runs/r69/add (both the
58f inputs F and the 58g outputs O live there). Usage: python r69_add.py det|seg|cf"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r58g_fg as G  # noqa: E402

G.F = G.O = G.R / "runs/r69/add"

if __name__ == "__main__":
    if sys.argv[1] == "cf":
        import r58g_cf
        r58g_cf.main()
    else:
        getattr(G, sys.argv[1])()
