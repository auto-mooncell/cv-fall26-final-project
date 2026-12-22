"""Build one blind rating sheet per edit from result videos.

    python evaluation/make_blind_sheets.py --results RESULTS --edits data/edits/removal_fixed.json --out sheets

RESULTS/<method>/<edit>.mp4 holds the results and RESULTS/source/<edit>.mp4 the source clips. Each sheet shows the source in the first
row and the methods below it under shuffled letters. The unedited source is added as a hidden check. sheets/key.json maps letters to
methods in the format that reproduce_tables.py reads; do not show it to the raters."""
import argparse
import json
import random
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

FRAMES = 8
SIZE = (240, 136)


def read_frames(path):
    with av.open(str(path)) as video:
        frames = [f.to_ndarray(format="rgb24") for f in video.decode(video=0)]
    picked = np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)
    return np.concatenate([np.asarray(Image.fromarray(frames[k]).resize(SIZE, Image.BILINEAR)) for k in picked], 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--edits", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    edits = json.loads(args.edits.read_text(encoding="utf8"))
    methods = sorted(d.name for d in args.results.iterdir() if d.is_dir() and d.name != "source")
    rng = random.Random(args.seed)
    key = {}
    for name, item in edits.items():
        source = args.results / "source" / f"{name}.mp4"
        available = [m for m in methods if (args.results / m / f"{name}.mp4").exists()]
        if not source.exists() or not available:
            continue
        order = available + ["N"]
        rng.shuffle(order)
        rows = [("source", read_frames(source))]
        for i, method in enumerate(order):
            path = source if method == "N" else args.results / method / f"{name}.mp4"
            rows.append((chr(65 + i), read_frames(path)))
        key[name] = {chr(65 + i): [method] for i, method in enumerate(order)}
        width = rows[0][1].shape[1]
        sheet = Image.new("RGB", (width, 40 + len(rows) * SIZE[1]))
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 4), f"{name}: {item.get('words') or item.get('prompt', '')}", fill="yellow")
        draw.text((4, 22), f"expected: {item.get('O', '')}", fill="yellow")
        for r, (label, row) in enumerate(rows):
            sheet.paste(Image.fromarray(row), (0, 40 + r * SIZE[1]))
            draw.rectangle([0, 40 + r * SIZE[1], 44, 54 + r * SIZE[1]], fill="black")
            draw.text((3, 41 + r * SIZE[1]), label, fill="yellow")
        sheet.save(args.out / f"{name}.jpg", quality=90)
    (args.out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf8")
    print(f"{len(key)} sheets written to {args.out}")


if __name__ == "__main__":
    main()
