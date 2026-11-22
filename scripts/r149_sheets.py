"""Round 149 (pre-registered 2c591ba; with round 147): one session on the 37 render-routed set-R edits. Rows: Z seeds
42 / 2 / 3 (round 120, R inactive), ZR seed 42 (R active, round 147), S seeds 42 / 2 / 3 (plain I2V + caption), Kiwi-Edit +
consequence text (KC), VACE-14B + consequence text (VC), source; rng 14949; layout as round 141; a missing file (S for the
one routed edit outside round-120 inputs_S) is left out of that sheet. Round-69 rm layout (full sheet
sheet_<it>.jpg + zoom sheet zoom_<it>.jpg, rows ORIGINAL, INPUT, lettered candidates, expected outcome footer). Candidates:
Ours (router v2 workflow: h3_Z where v2 renders, MiniMax otherwise), MiniMax, ROSE, EffectErase, Kiwi-Edit, VOID, source;
seed 42; identical files share one row; letters shuffled with rng 14141.
-> runs/r141/blind/, key runs/r141/blind/key.json (letter -> arms), expect.txt."""
import hashlib, json, random, sys, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r69_sheets as S69  # noqa: E402
import r40_strips as S  # noqa: E402
RUN = R / "runs"; RM = RUN / "r69/rm"; O = RUN / "r149/blind"
SRC = "__source__"


def route(ct, v1, it):
    x = ct.get(it)
    if x and x.get("key"):
        return x["d0.3"]["run"] >= 2
    return bool(v1[it]["hit"])


def main():
    O.mkdir(parents=True, exist_ok=True)
    its = S69.rm_items()
    ct = json.load(open(RUN / "r128/contact_r69.json")); v1 = json.load(open(RUN / "r74/route_r69.json"))
    rng = random.Random(14949)
    key, exp = {}, []
    for it in sorted(i for i in its if route(ct, v1, i)):
        v = its[it]
        mm = RM / "minimax" / f"r69_{it}__s42.npz"
        files = {f"Z_s{k}": RUN / "r120/h3_Z" / f"{it}__f3_s{k}.npz" for k in (42, 2, 3)}
        files.update({f"S_s{k}": RUN / "r120/h3_S" / f"{it}__f3_s{k}.npz" for k in (42, 2, 3)})
        files.update({"ZR": RUN / "r147/h3_ZR" / f"{it}__f3_s42.npz", "KC": RUN / "r149/kiwi" / f"r69_{it}__s42.npz",
                      "VC": RUN / "r149/vace" / f"r69_{it}__s42.npz"})
        files = {a: f for a, f in files.items() if Path(f).exists() or not a.startswith("S_")}
        rows = {}
        for a, f in files.items():
            assert Path(f).exists(), f
            rows.setdefault(str(f), []).append(a)
        rows[SRC] = ["N"]
        fl = sorted(rows)
        rng.shuffle(fl)
        key[it] = {chr(65 + j): {"file": f, "arms": rows[f]} for j, f in enumerate(fl)}
        src = S69.read(R / v["src"] / "src.mp4")
        none = np.load(RM / "edit" / it / "none.npy")
        vids = {L: (src if x["file"] == SRC else np.load(x["file"])["gen"]) for L, x in key[it].items()}
        rws = [S.row(src, f"{it} ORIGINAL"), S.row(none, f"{it} INPUT ({v['side']})")] + [S.row(vids[L], L) for L in sorted(vids)]
        t = Image.new("RGB", (rws[0].shape[1], 30), (20, 20, 20))
        ImageDraw.Draw(t).multiline_text((4, 2), textwrap.fill("expected: " + v["O"], 260), fill=(0, 255, 255))
        Image.fromarray(np.concatenate(rws + [np.asarray(t)], 0)).save(O / f"sheet_{it}.jpg", quality=80)
        b = v["box"] if not isinstance(v["box"], str) else json.loads(v["box"])
        cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        x0, y0 = int(np.clip(cx - 150, 0, 960 - 300)), int(np.clip(cy - 100, 0, 544 - 200))

        def zrow(fv, lab):
            im = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(fv[min(k, len(fv) - 1)]).resize((960, 544)))
                                                 [y0:y0 + 200, x0:x0 + 300] for k in S69.ZK], 1))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 9 * len(lab) + 8, 15], fill=(0, 0, 0))
            d.text((3, 2), lab, fill=(255, 255, 0))
            return np.asarray(im)
        zr = [zrow(src, f"{it} ORIGINAL"), zrow(none, "INPUT")] + [zrow(vids[L], L) for L in sorted(vids)]
        hdr = Image.new("RGB", (zr[0].shape[1], 16), (20, 20, 20))
        ImageDraw.Draw(hdr).text((4, 2), "frames " + " ".join(map(str, S69.ZK)), fill=(0, 255, 255))
        Image.fromarray(np.concatenate([np.asarray(hdr)] + zr, 0)).save(O / f"zoom_{it}.jpg", quality=85)
        exp.append(f"{it} [{v['side']}-removal] {v['words']} -> {v['O']}")
        print("sheet", it, len(vids), flush=True)
    (O / "expect.txt").write_text("\n".join(exp) + "\n")
    kp = O / "key.json"
    json.dump(key, open(kp, "w"), indent=1)
    print("key sha256", hashlib.sha256(kp.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
