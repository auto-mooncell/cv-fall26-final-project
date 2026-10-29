"""Round 22: track score v2. The v1 score (eval_heldout_pairs.track) rewards any change of the pasted object's
appearance: an erased / recoloured object becomes a foreground blob at the object's rest position, which is where the
target's consequence happens (the mover stops there, or the object is pushed from there), so the chamfer distance to
the target drops. Null check 2026-10-28: erasing the object and letting the mover roll on as in the source scores
+0.156 on the held-out set, above every editor (base +0.08, E5 +0.17).
v2 separates the two things an edit must get right:
  rel_mover : the v1 chamfer score computed on the foreground OUTSIDE the pasted object's rest region (insert_mask
              dilated by OBJ_PAD px), i.e. on the mover (and, for Physics 101, on the pushed object once it has left
              its rest region). An erased / recoloured object no longer counts as a consequence.
  obj_change: mean over frames >= t_e of the fraction of insert_mask pixels where |gen - cond| > 30, i.e. how much the
              pasted object itself was altered (0 = kept exactly; ~1 = erased / recoloured; on Physics 101 the target
              itself has obj_change > 0 because the block is pushed away, so compare with the target's value).
Usage as a library: track2(gen, cond, tgt, te, insert_mask) -> dict(rel_mover, D, D_none, obj_change, obj_change_tgt)
or None when the target does not differ from cond after t_e (a miss)."""
import cv2
import numpy as np

from eval_heldout_pairs import CAP, chamfer, foreground

OBJ_PAD = 5


def track2(gen, cond, tgt, te, insert_mask):
    gen, cond, tgt = (x.astype(np.float32) for x in (gen, cond, tgt))
    bg = np.median(np.concatenate([cond[te:], tgt[te:]]), axis=0)
    k = 2 * OBJ_PAD + 1
    obj = cv2.dilate(insert_mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    fv, fn, fp = (foreground(v, bg) & ~obj for v in (gen, cond, tgt))
    frames = [t for t in range(te, len(tgt)) if (np.abs(tgt[t] - cond[t]).max(-1) > 30).sum() >= 20]
    if not frames:
        return None
    D = float(np.mean([chamfer(fv[t], fp[t]) for t in frames]))
    Dn = float(np.mean([chamfer(fn[t], fp[t]) for t in frames]))
    m = insert_mask
    oc = float(np.mean([(np.abs(gen[t] - cond[t]).max(-1) > 30)[m].mean() for t in range(te, len(tgt))])) if m.any() else None
    oct_ = float(np.mean([(np.abs(tgt[t] - cond[t]).max(-1) > 30)[m].mean() for t in range(te, len(tgt))])) if m.any() else None
    return {"rel_mover": (Dn - D) / max(Dn + D, 1e-6), "D": D, "D_none": Dn, "obj_change": oc, "obj_change_tgt": oct_}
