"""Round 124h (amendment to round 124, 2026-11-16, start the human study now, online): human blind rating of the
MAIN-TABLE arms on round-69 set R, independent of the round-120 key (the ablation renders are not finished; the human
study checks the main claim). Pages chosen as round 124 (rng 12424, stratified by item prefix): 12 render items + 6
MiniMax-routed items. Candidates per page, shuffled per page (rng 12425), letters A..: render items Z (round-120 region
render, s42), MiniMax-Remover, EffectErase, Kiwi-Edit, ROSE, N (the unedited source = control); MiniMax items: Z (= the
MiniMax output), G (every item rendered: the round-120 region render), EffectErase, Kiwi-Edit, ROSE, N.
-> runs/r124h/package/<page>/{orig,input,A..}.mp4 (640x360, 24 fps, H.264), runs/r124h/package/items.json (no arms),
   runs/r124h/key.json (letters -> arms; never published)."""
import json, random, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r124h"
S69 = R / "runs/r69/rm"
FF = "/path/to/tools/ffbin/ffmpeg"


def mp4(frames, dst):
    frames = np.asarray(frames)
    if frames.shape[1:3] != (360, 640):
        frames = np.stack([np.asarray(Image.fromarray(f).resize((640, 360), Image.BILINEAR)) for f in frames])
    p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "24",
                          "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", str(dst)],
                         stdin=subprocess.PIPE)
    p.communicate(frames.astype(np.uint8).tobytes())


def gen(p):
    z = np.load(p)
    return z["gen"] if "gen" in z.files else z[z.files[0]]


def main():
    route = json.load(open(R / "runs/r120/route.json"))
    items = json.load(open(S69 / "items.json"))
    rng = random.Random(12424)
    by = {"render": {}, "minimax": {}}
    for it, x in route.items():
        by[x["route"]].setdefault(it[:1], []).append(it)
    pick = []
    for how, n in (("render", 12), ("minimax", 6)):
        groups = [sorted(v) for _, v in sorted(by[how].items())]
        for g in groups:
            rng.shuffle(g)
        while sum(1 for p in pick if route[p]["route"] == how) < n:
            for g in groups:
                if g and sum(1 for p in pick if route[p]["route"] == how) < n:
                    pick.append(g.pop())
    rng2 = random.Random(12425)
    rng2.shuffle(pick)
    key, pages = {}, []
    for k, it in enumerate(pick):
        how = route[it]["route"]
        arms = {"Z": R / "runs/r120/h3_Z" / f"{it}__f3_s42.npz" if how == "render" else S69 / "minimax" / f"r69_{it}__s42.npz",
                "EE": S69 / "effecterase" / f"r69_{it}__s42.npz", "K": S69 / "kiwi" / f"r69_{it}__s42.npz",
                "ROSE": R / "runs/r120/rose" / f"r69_{it}__s42.npz", "N": "__source__"}
        if how == "render":
            arms["MM"] = S69 / "minimax" / f"r69_{it}__s42.npz"
        else:  # amendment b (before any label): the render-everything arm G (round-120 ablation) on MiniMax-routed items
            arms["G"] = R / "runs/r120/h3_Z" / f"{it}__f3_s42.npz"
        names = sorted(arms)
        rng2.shuffle(names)
        page = f"p{k + 1:02d}"
        d = O / "package" / page
        d.mkdir(parents=True, exist_ok=True)
        src = np.load(S69 / "edit" / it / "src.npy")
        if not (d / "orig.mp4").exists():
            mp4(src, d / "orig.mp4")
            mp4(np.load(S69 / "edit" / it / "none.npy"), d / "input.mp4")
        key[page] = {"item": it, "route": how, "side": items[it]["side"], "letters": {}}
        for j, a in enumerate(names):
            L = chr(65 + j)
            key[page]["letters"][L] = a
            if not (d / f"{L}.mp4").exists():
                mp4(src if arms[a] == "__source__" else gen(arms[a]), d / f"{L}.mp4")
        pages.append({"page": page, "edit": items[it]["words"], "side": items[it]["side"], "expected": items[it]["O"],
                      "letters": [chr(65 + j) for j in range(len(names))]})
        print(page, it, how, len(names), flush=True)
    json.dump(pages, open(O / "package" / "items.json", "w"), indent=1, ensure_ascii=False)
    json.dump(key, open(O / "key.json", "w"), indent=1)
    print("pages", len(pages), "clips", sum(len(p["letters"]) for p in pages), flush=True)


if __name__ == "__main__":
    main()
