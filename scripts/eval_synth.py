"""Synthetic-val track-PES of trained track models on a data root's val*/test* splits (round 4: old models on the
overlap-free tracks_v5 sets). Usage: eval_synth.py DATA_ROOT NAME=CKPT ..."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import track_model as M  # noqa: E402

root = Path(sys.argv[1])
dev = "cuda" if torch.cuda.is_available() else "cpu"
splits = {d.name: M.load_split(d) for d in sorted(root.iterdir()) if d.is_dir() and d.name.startswith(("val", "test")) and not d.name.endswith("_phys")}
for spec in sys.argv[2:]:
    name, ck = spec.split("=", 1)
    net = M.load(Path(ck)).to(dev)
    print(name, {k: {m: round(x, 4) for m, x in M.evaluate(net, v, dev).items() if m in ("track_pes", "contact_p", "contact_r", "contact_f1")} for k, v in splits.items()}, flush=True)
