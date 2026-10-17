"""Aggregate PCVE ADD results per method over seeds: PES (mean/median, #positive), PSNR, SSIM, LPIPS, CLIP.

Prediction dirs named <method>_s<seed>[<suffix>] are grouped as <method><suffix>; others stand alone.
"""
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

root = Path("/path/to/project/runs/pcve_eval_root/predictions")
skip = {"no_edit", "wan2_ti2v_5b", "goal_force", "vace_1p3b", "vace13b_paste", "vace13b_lora"}
groups = defaultdict(list)
for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "metrics.json").exists() and p.name not in skip):
    groups[re.sub(r"_s\d+", "", d.name)].append(d)

per_case = defaultdict(dict)
print(f"{'method':22s} {'n':>3s} {'PES mean':>9s} {'PES med':>8s} {'#PES>0':>7s} {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} {'CLIP':>6s}")
for m, dirs in sorted(groups.items()):
    pes, psnr, ssim, lp, clip = [], [], [], [], []
    for d in dirs:
        for c in json.loads((d / "metrics.json").read_text())["per_case"]:
            if c.get("edit_kind") != "ADD":
                continue
            ph = c.get("physics") or c
            if ph.get("pes") is not None:
                pes.append(ph["pes"])
                per_case[c["case_id"]].setdefault(m, []).append(ph["pes"])
            for key, lst in (("psnr", psnr), ("ssim", ssim), ("lpips", lp), ("clip_sim", clip)):
                v = c.get(key, (c.get("perceptual") or {}).get(key))
                if v is not None:
                    lst.append(v)
    f = lambda xs: f"{st.mean(xs):6.3f}" if xs else "   n/a"
    print(f"{m:22s} {len(pes):3d} {st.mean(pes) if pes else float('nan'):9.3f} {st.median(pes) if pes else float('nan'):8.3f} "
          f"{sum(p > 0 for p in pes):4d}/{len(pes):<2d} {f(psnr)} {f(ssim)} {f(lp)} {f(clip)}")
print("\nper-case PES (mean over seeds):")
for case, d in sorted(per_case.items()):
    print(f"  {case:30s} " + "  ".join(f"{m}={st.mean(v):+.2f}" for m, v in sorted(d.items())))
