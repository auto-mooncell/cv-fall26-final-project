"""Round 51 baseline Copy: the edited input video itself (the frame-11 edit carried through all 96 frames with the
original motion; edit/<it>/none.npy), i.e. the ideal output of an edit-propagation method. Deterministic: seed 42 is
written, seeds 2 and 3 are symlinks to it. -> runs/r51/copy/<id>__s<seed>.npz"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

d, todo, its = C.todo("copy")
# removals are not defined for Copy: none.npy covers only the object's frame-11 region, so once the object moves in the
# original it reappears (a ghost); a propagation method that tracks the object is what VACE with the track mask gives.
for i in sorted({i for i, _ in todo if its[i]["kind"] == "insert"}):
    a = d / f"{i}__s42.npz"
    if not a.exists():
        C.save(a, C.none(its[i]), 96)
    for s in (2, 3):
        b = d / f"{i}__s{s}.npz"
        if not b.exists():
            os.symlink(a.name, b)
    print("copy", i, flush=True)
