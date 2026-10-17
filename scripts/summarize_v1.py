"""Aggregate PCVE ADD results per method over seeds: PES (mean/median, #positive), PSNR, SSIM, LPIPS, CLIP."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

root = Path("/path/to/project/runs/pcve_eval_root/predictions")
methods = {"paste_only": ["paste_only"]}
for m in ("vace13b_paste", "lora_v0", "lora_v1"):
    methods[m] = [f"{m}_s{s}" for s in (42, 43, 44)]

per_case = defaultdict(dict)
print(f"{'method':14s} {'n':>3s} {'PES mean':>9s} {'PES med':>8s} {'#PES>0':>7s} {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} {'CLIP':>6s}")
for m, runs in methods.items():
    pes, psnr, ssim, lp, clip = [], [], [], [], []
    for run in runs:
        f = root / run / "metrics.json"
        if not f.exists():
            continue
        for c in json.loads(f.read_text())["per_case"]:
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
    print(f"{m:14s} {len(pes):3d} {st.mean(pes) if pes else float('nan'):9.3f} {st.median(pes) if pes else float('nan'):8.3f} "
          f"{sum(p > 0 for p in pes):4d}/{len(pes):<2d} {f(psnr)} {f(ssim)} {f(lp)} {f(clip)}")
print("\nper-case PES (mean over seeds):")
for case, d in sorted(per_case.items()):
    print(f"  {case:32s} " + "  ".join(f"{m}={st.mean(v):+.2f}" for m, v in d.items()))
