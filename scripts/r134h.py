"""Round 134h (human study for additions): 12 pages from the 64 moving-camera additions (rounds 58f / 69),
6 per source set, picked with rng 13413; candidates per page shuffled with rng 13414: CF (ours), Kiwi-Edit, VACE-14B
(round 133), N (the unedited source = control). -> runs/r134h/package/<page>/{orig,A..}.mp4 (640x360, source fps),
package/items.json (no arms), key.json (never published)."""
import json, random, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
R = Path("/path/to/project")
O = R / "runs/r134h"
FF = "/path/to/tools/ffbin/ffmpeg"


def mp4(frames, dst, fps):
    frames = np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in frames])
    p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    p.communicate(frames.astype(np.uint8).tobytes())


def main():
    sets = [("r58f", R / "runs/r58f", R / "runs/r58g/CF"), ("r69", R / "runs/r69/add", R / "runs/r69/add/CF")]
    rng = random.Random(13413)
    pick = []
    for name, base, cf in sets:
        ids = sorted(json.load(open(base / "items.json")))
        rng.shuffle(ids)
        pick += [(name, base, cf, i) for i in ids[:6]]
    rng2 = random.Random(13414)
    rng2.shuffle(pick)
    key, pages = {}, []
    for k, (name, base, cf, it) in enumerate(pick):
        v = json.load(open(base / "items.json"))[it]
        arms = {"CF": cf / f"{it}.npz", "K": base / "K" / f"{it}.npz", "VACE": R / "runs/r133/vace" / f"{it}__s42.npz", "N": "__source__"}
        missing = [a for a, p in arms.items() if p != "__source__" and not Path(p).exists()]
        if missing:
            print("missing", it, missing); sys.exit(1)
        names = sorted(arms); rng2.shuffle(names)
        page = f"a{k + 1:02d}"
        d = O / "package" / page; d.mkdir(parents=True, exist_ok=True)
        src = np.load(base / "src" / f"{it}.npy")
        fps = round(float(v.get("fps", 15)))
        mp4(src, d / "orig.mp4", fps)
        key[page] = {"item": it, "set": name, "letters": {}}
        for j, a in enumerate(names):
            L = chr(65 + j); key[page]["letters"][L] = a
            g = src if arms[a] == "__source__" else np.load(arms[a])["gen"]
            mp4(g, d / f"{L}.mp4", fps)
        pages.append({"page": page, "edit": v["prompt"].rstrip("."), "side": "add", "expected": f"The {v['obj']} appears as asked, rests on its surface and stays fixed in the scene as the camera moves; everything else is unchanged.",
                      "letters": [chr(65 + j) for j in range(len(names))], "noinput": True})
        print(page, it, name, flush=True)
    json.dump(pages, open(O / "package" / "items.json", "w"), indent=1, ensure_ascii=False)
    json.dump(key, open(O / "key.json", "w"), indent=1)
    print("pages", len(pages))


if __name__ == "__main__":
    main()
