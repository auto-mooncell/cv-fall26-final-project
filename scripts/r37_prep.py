"""Round 37 prep (no GPU): source clips in the round-36 format for the 8 edit items, and the switch frame (pinned frame
11) of each with a 40 px coordinate grid (960x544) for choosing edit regions. -> runs/r37/src/<item>/src.mp4,
runs/r37/grid.jpg"""
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
ITEMS = {"E1": "0050", "E2": "0125", "E3": "0023", "E4": "0017", "E5": "0020", "E6": "0173", "E7": "0152", "E8": "0179"}


def main():
    sys.path.insert(0, str(R / "scripts"))
    import r36_inputs as I
    vids = {f.name[:4]: f for f in (R / "data/piq_full/videos").glob("*.mp4")}
    tiles = []
    for e, s in ITEMS.items():
        d = R / "runs/r37/src" / e
        d.mkdir(parents=True, exist_ok=True)
        old = next((p for p in (R / "runs/r36/inputs").glob(f"H_{s}_*")), None)
        if not (d / "src.mp4").exists():
            if old is not None:
                (d / "src.mp4").symlink_to((old / "src.mp4").resolve())
            else:
                with av.open(str(vids[s])) as c:
                    fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in c.decode(video=0)]
                idx = np.clip(np.round(I.T - I.T_E * 30 / 24 + np.arange(I.N) * 30 / 24).astype(int), 0, len(fr) - 1)
                I.write(d / "src.mp4", np.stack([fr[i] for i in idx]))
        with av.open(str(d / "src.mp4")) as c:
            f11 = [x.to_ndarray(format="rgb24") for x in c.decode(video=0)][11]
        Image.fromarray(f11).save(d / "f11.png")
        im = Image.fromarray(f11)
        dr = ImageDraw.Draw(im)
        for x in range(0, 960, 40):
            dr.line([(x, 0), (x, 543)], fill=(255, 0, 0) if x % 200 == 0 else (255, 255, 0), width=1)
            if x % 80 == 0:
                dr.text((x + 2, 2), str(x), fill=(255, 0, 0))
        for y in range(0, 544, 40):
            dr.line([(0, y), (959, y)], fill=(255, 0, 0) if y % 200 == 0 else (255, 255, 0), width=1)
            if y % 80 == 0:
                dr.text((2, y + 2), str(y), fill=(255, 0, 0))
        dr.rectangle([0, 520, 140, 543], fill=(0, 0, 0))
        dr.text((4, 524), f"{e} {s}", fill=(0, 255, 255))
        tiles.append(np.asarray(im))
    rows = [np.concatenate(tiles[i:i + 2], 1) for i in range(0, 8, 2)]
    Image.fromarray(np.concatenate(rows, 0)).save(R / "runs/r37/grid.jpg", quality=85)
    print("prep done")


if __name__ == "__main__":
    main()
