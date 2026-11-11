"""Round 50a video page data (unblinded): per item the moving-camera original, the edited frame 11, all 27 H3 clips
(S / L / O x seeds 42 / 2 / 3) as small base64 mp4s, the layer text, the expected outcome and my blind labels.
Fills the template's __DATA__ -> runs/r50/demo/r50_demo.html. Usage (venv cosmos25): python r50_demo_data.py TEMPLATE"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r50"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
import r39b_inputs as C  # noqa: E402
import r44_html as H  # noqa: E402  (mp4)

items = json.load(open(O / "items.json"))
pred = json.load(open(O / "pred.json"))
key = json.load(open(O / "blind_key.json"))
lab = json.load(open(O / "labels_clips.json"))
SEEDS = (42, 2, 3)


def jpg(a):
    b = io.BytesIO()
    Image.fromarray(a).resize((480, 272), Image.LANCZOS).save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


out = []
for it, v in items.items():
    inv = {a: L for L, a in key[it].items()}
    labs = {arm: {str(s): lab[it][ord(inv[f"{arm}_s{s}"]) - 65] for s in SEEDS} for arm in ("S", "L", "O")}
    text = pred[it]["PF2"] if v["kind"] == "remove" else pred[it]["PF4"]
    out.append({
        "id": it, "kind": v["kind"], "side": v["side"], "edit": v["words"],
        "L": C.clean(text), "O": v["O"],
        "orig": H.mp4(R37.read(R / v["src"] / "src.mp4")),
        "frame": jpg(np.load(O / "edit" / it / "none.npy")[11]),
        "gen": {arm: {str(s): H.mp4(np.load(O / f"h3_{arm}" / f"{it}__f3_s{s}.npz")["gen"]) for s in SEEDS}
                for arm in ("S", "L", "O")},
        "lab": labs,
    })
    print(it, labs, flush=True)
tpl = open(sys.argv[1], encoding="utf-8").read()
(O / "demo").mkdir(exist_ok=True)
(O / "demo" / "r50_demo.html").write_text(tpl.replace("__DATA__", json.dumps(out)), encoding="utf-8")
print("size MB", round((O / "demo" / "r50_demo.html").stat().st_size / 1e6, 2))
