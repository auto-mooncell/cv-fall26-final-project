"""Run the official PCVE-RigidBench compute_metrics.py with project-local tracker weights.

The harness hard-codes the authors' SAM2.1 checkpoint path as a default argument of the tracker; this
wrapper rebinds that default to our staged copy and then executes compute_metrics.py unchanged.
Usage: run_pcve_eval.py <compute_metrics args...>
"""
import os
import runpy
import sys
from pathlib import Path

HARNESS = Path(os.environ["PROJECT_ROOT"]) / "third_party/PCVE-RigidBench/eval"
SAM2_CKPT = os.environ["PROJECT_ROOT"] + "/weights/sam2.1/sam2.1_hiera_large.pt"

sys.path.insert(0, str(HARNESS))
import metrics.grounded_sam2_tracker as tracker  # noqa: E402

tracker.SAM2_CKPT = SAM2_CKPT
for obj in vars(tracker).values():
    init = getattr(obj, "__init__", None)
    defaults = getattr(init, "__defaults__", None)
    if defaults and any(d == "/remote-home/chenyuanjie/models/sam2.1-hiera-large/sam2.1_hiera_large.pt" for d in defaults):
        init.__defaults__ = tuple(SAM2_CKPT if str(d).endswith("sam2.1_hiera_large.pt") else d for d in defaults)

sys.argv = [str(HARNESS / "compute_metrics.py")] + sys.argv[1:]
runpy.run_path(str(HARNESS / "compute_metrics.py"), run_name="__main__")
