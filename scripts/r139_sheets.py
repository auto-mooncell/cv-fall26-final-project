"""Round 139 blind sheets (pre-registered 5f5c425): the chain set re-rated in one session. Per item the 16 clips
L (round 53 arm) / VOID / MiniMax / ROSE / EffectErase x seeds 42/2/3 + source (N) are shuffled (rng 13909) and split into
2 sheets of 8 rows; round-53 layout (r53_sheets.row: 6 zoomed frames + the last frame in full), top rows src and ed.
-> runs/r139/blind/<item>_<k>.jpg, key runs/r139/blind/key.json, runs/r139/blind/items.json (edit words, side, expected)."""
import hashlib, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
import r53_sheets as S  # noqa: E402
R = Path("/path/to/project")
O = R / "runs/r139/blind"


def main():
    O.mkdir(parents=True, exist_ok=True)
    rng = random.Random(13909)
    key, info = {}, {}
    its53 = json.load(open(R / "runs/r53/items.json"))
    its49 = json.load(open(R / "runs/r49/items.json"))
    for it in S.ITEMS:
        v = its49[it] if it == "P141rm" else its53[it]
        info[it] = {"side": v["side"], "edit": v["words"], "expected": v["O"]}
        z = S.ZOOM[it[:4] if it.startswith("P141") else it[:3]]
        inp = (R / "runs/r49/inputs_L/P141rm") if it == "P141rm" else (S.O / "inputs_L" / it)
        src = S.read(inp / "src.mp4")
        top = [("src", src), ("ed", S.read(inp / "none.mp4"))]
        ks = [f"L_s{s}" for s in S.SEEDS] + [f"{m}|{s}" for m in ("void", "minimax", "rose", "effecterase") for s in S.SEEDS] + ["N"]
        rng.shuffle(ks)
        for j in range(2):
            part = ks[j * 8:(j + 1) * 8]
            rows = top + [(str(j * 8 + i + 1), src if k == "N" else S.clip(it, k)) for i, k in enumerate(part)]
            img = Image.fromarray(np.concatenate([S.row(x, z) for _, x in rows], 0))
            dr = ImageDraw.Draw(img)
            for r, (lab, _) in enumerate(rows):
                dr.rectangle([0, r * S.TH, 30, r * S.TH + 16], fill=(0, 0, 0))
                dr.text((3, r * S.TH + 2), lab, fill=(255, 255, 0))
            img.save(O / f"{it}_{j}.jpg", quality=88)
            for i, k in enumerate(part):
                key[f"{it}|{j * 8 + i + 1}"] = k
            print(it, j, flush=True)
    json.dump(info, open(O / "items.json", "w"), indent=1)
    kp = O / "key.json"
    json.dump(key, open(kp, "w"), indent=1)
    print("key sha256", hashlib.sha256(kp.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
