"""Zone coverage of the true consequence for every pair in a train dir -> DIR/zone_coverage.json (round 20 E5 filter)."""
import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zone import zone_mask, coverage


def one(f):
    d = np.load(f); te = int(d["t_e"])
    return f.name, coverage(zone_mask(d["source"], d["cond"], te), d["cond"], d["target"], te)


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("pair_*.npz"))
    with Pool(int(sys.argv[2])) as p:
        res = dict(p.imap_unordered(one, files, chunksize=8))
    (Path(sys.argv[1]) / "zone_coverage.json").write_text(json.dumps(res))
    cov = np.array([v["coverage"] for v in res.values()])
    print(len(cov), "mean %.3f" % cov.mean(), ">=0.95: %d" % (cov >= 0.95).sum(), ">=0.9: %d" % (cov >= 0.9).sum())
