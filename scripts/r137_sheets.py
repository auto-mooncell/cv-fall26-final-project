"""Round 137 blind sheets (pre-registered 7f1b22d): CF / VACE-std (fixed frame-11 mask) / VACE-track (round 133) / source on
the 64 moving-camera additions, three fresh raters, round-58g c/s/w definitions. Same layout as round 69 set A (r69_sheets.add: 12 frames linspace 0..80 in two halves,
full + zoom on the track box), rows src + CF, VSTD, VACE, N shuffled with rng 13707, same sorted video order.
-> runs/r137/blind137/<nn>.jpg, key runs/r137/blind137/key.json (sha256 committed before any label)."""
import hashlib, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r69_sheets as S  # noqa: E402

D = R / "runs/r137/blind137"
VACE = R / "runs/r133/vace"
VSTD = R / "runs/r137/vace_std"


def main():
    FR = np.round(np.linspace(0, 80, 12)).astype(int)
    TW, TH = 240, 136
    D.mkdir(parents=True, exist_ok=True)
    vids = S.add_videos()
    rng = random.Random(13707)
    key = {}
    for vid in vids:
        order = ["CF", "VSTD", "VACE", "N"]
        rng.shuffle(order)
        key[vid] = order
    miss = [v for v, it in vids.items() if not (Path(it["CF"]).exists() and (VSTD / f"{v}__s42.npz").exists()
                                                and (VACE / f"{v}__s42.npz").exists())]
    assert not miss, ("clips missing", miss)
    for n, (vid, it) in enumerate(vids.items()):
        x0, y0, x1, y1 = S.zbox(it["base"], vid)
        src = np.load(Path(it["base"]) / "src" / f"{vid}.npy")
        arm = {"N": src, "CF": np.load(it["CF"])["gen"], "VSTD": np.load(VSTD / f"{vid}__s42.npz")["gen"],
               "VACE": np.load(VACE / f"{vid}__s42.npz")["gen"]}
        for a, v in arm.items():
            assert v.shape == src.shape, (vid, a, v.shape, src.shape)
        rows = [("src", src)] + [(str(i + 1), arm[a]) for i, a in enumerate(key[vid])]
        blocks = []
        for half in (FR[:6], FR[6:]):
            full = [np.concatenate([np.asarray(Image.fromarray(v[i]).resize((TW, TH), Image.BILINEAR)) for i in half], 1)
                    for _, v in rows]
            zoom = [np.concatenate([np.asarray(Image.fromarray(v[i][y0:y1, x0:x1]).resize((TW, TH), Image.BICUBIC))
                                    for i in half], 1) for _, v in rows]
            blocks += [np.concatenate(full, 0), np.concatenate(zoom, 0)]
        sep = np.full((8, TW * 6, 3), 255, np.uint8)
        img = np.concatenate([np.full((20, TW * 6, 3), 0, np.uint8)] + sum([[b, sep] for b in blocks], [])[:-1], 0)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.text((4, 4), f"{n:02d} {it['prompt'][:150]}   frames {list(FR[:6])} / {list(FR[6:])}", fill=(255, 255, 0))
        y = 20
        for b in range(4):
            for r, (lab, _) in enumerate(rows):
                dr.rectangle([0, y + r * TH, 34, y + r * TH + 18], fill=(0, 0, 0))
                dr.text((3, y + r * TH + 3), lab, fill=(255, 255, 0))
            y += len(rows) * TH + 8
        im.save(D / f"{n:02d}.jpg", quality=88)
        print(n, vid, flush=True)
    kp = D / "key.json"
    json.dump(key, open(kp, "w"), indent=1)
    prompts = {f"{n:02d}": it["prompt"] for n, (vid, it) in enumerate(vids.items())}
    json.dump(prompts, open(D / "prompts.json", "w"), indent=1)
    print("key sha256", hashlib.sha256(kp.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
