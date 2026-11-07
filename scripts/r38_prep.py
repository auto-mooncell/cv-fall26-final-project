"""Round 38 prep (no GPU): source clips (round-36 format) for candidate edit scenes, the switch frame with a 40 px grid
(for edit regions) and an 8-frame strip of the real continuation (to choose edits with a clear consequence).
-> runs/r38/src/<item>/src.mp4, runs/r38/grid_<k>.jpg, runs/r38/strips_<k>.jpg"""
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
ITEMS = ["0005", "0032", "0047", "0053", "0062", "0095", "0104", "0107", "0113", "0116", "0134", "0143", "0146", "0170",
         "0194", "0197"]
KS = (0, 11, 20, 32, 48, 64, 80, 95)


def grid(f11, lab):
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
    dr.rectangle([0, 520, 200, 543], fill=(0, 0, 0))
    dr.text((4, 524), lab, fill=(0, 255, 255))
    return np.asarray(im)


def main():
    sys.path.insert(0, str(R / "scripts"))
    import r36_inputs as I
    vids = {f.name[:4]: f for f in (R / "data/piq_full/videos").glob("*.mp4")}
    names = {f.name[:4]: f.stem.split("trimmed-")[-1] for f in (R / "data/piq_full/videos").glob("*.mp4")}
    grids, strips = [], []
    for s in ITEMS:
        d = R / "runs/r38/src" / s
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "src.mp4").exists():
            with av.open(str(vids[s])) as c:
                fr = [x.to_ndarray(format="rgb24", width=960, height=544) for x in c.decode(video=0)]
            idx = np.clip(np.round(I.T - I.T_E * 30 / 24 + np.arange(I.N) * 30 / 24).astype(int), 0, len(fr) - 1)
            I.write(d / "src.mp4", np.stack([fr[i] for i in idx]))
        with av.open(str(d / "src.mp4")) as c:
            v = [x.to_ndarray(format="rgb24") for x in c.decode(video=0)]
        lab = f"{s} {names[s][:24]}"
        grids.append(grid(v[11], lab))
        st = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(v[min(k, len(v) - 1)]).resize((240, 136))) for k in KS], 1))
        ImageDraw.Draw(st).text((3, 2), lab, fill=(255, 255, 0))
        strips.append(np.asarray(st))
        print(s, len(v), flush=True)
    for k in range(0, len(grids), 4):
        rows = [np.concatenate(grids[i:i + 2], 1) for i in range(k, k + 4, 2)]
        Image.fromarray(np.concatenate(rows, 0)).save(R / f"runs/r38/grid_{k // 4}.jpg", quality=85)
    for k in range(0, len(strips), 8):
        Image.fromarray(np.concatenate(strips[k:k + 8], 0)).save(R / f"runs/r38/strips_{k // 8}.jpg", quality=85)
    print("prep done")


if __name__ == "__main__":
    main()
