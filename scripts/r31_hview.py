"""Round 31: sheets to check the hindsight captions on set H. Per scenario one row: window frame 0, the switch frame, then
real frames at +0.5 +1 +1.75 +2.5 +3.5 s, and a text panel (index, name, hindsight caption). 9 rows per sheet ->
runs/r31/hsheets/h<k>.jpg"""
import json
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r31"
SW = 89
OFF = (-14, 0, 15, 30, 52, 75, 105)


def main():
    import sys
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    hind = json.load(open(O / "pred/hind.json"))
    (O / "hsheets").mkdir(exist_ok=True)
    rows = []
    for i, (n, f) in enumerate(P.h_items()):
        with av.open(str(f)) as c:
            v = [x.to_ndarray(format="rgb24", width=480, height=270) for x in c.decode(video=0)]
        cells = [v[min(len(v) - 1, SW + o)] for o in OFF]
        panel = Image.new("RGB", (640, 169), (20, 20, 20))
        ImageDraw.Draw(panel).multiline_text((6, 4), "\n".join(textwrap.fill(t, 100) for t in (f"{i}: {n}", "HIND: " + hind.get(n, "-"))), fill=(255, 255, 0))
        rows.append(np.concatenate([np.asarray(Image.fromarray(x).resize((300, 169))) for x in cells] + [np.asarray(panel)], 1))
    for k in range(0, len(rows), 9):
        Image.fromarray(np.concatenate(rows[k:k + 9], 0)).save(O / "hsheets" / f"h{k // 9}.jpg", quality=82)
    print(len(rows))


if __name__ == "__main__":
    main()
