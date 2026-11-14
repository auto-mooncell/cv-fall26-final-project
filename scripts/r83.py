"""Round 83 (pre-registered in RESEARCH.md): predicted paths + path video on the round-67 comparison clips.
  detect  (void env + pcve_eval_site, GPU; cwd third_party/PCVE-RigidBench/eval) -> runs/r83/bodies/<key>.npz
  predict (cosmos25, CPU)  -> runs/r83/pred/<key>.npz, runs/r83/route.json
  rose    (cosmos25 + effecterase_pydeps, GPU) -> runs/r83/rose/<key>.npz
  build   (cosmos25, CPU)  -> runs/r83/inputs_<r>{,_rm}/<it>, runs/r83/zones_<r>/<it>.npz
  assemble (cosmos25, CPU) -> runs/r83/Z/<key>__s<seed>.npz"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
O = R / "runs/r83"
sys.path.insert(0, str(R / "scripts"))
sys.path.insert(0, str(R / "src"))
W, Hh = 960, 544


def clips():
    r82 = json.load(open(R / "runs/r82/route.json"))
    return [k for k, v in r82.items() if v["route"] == "render"]


def parts(key):
    r, it = key.split("_", 1)
    ed = R / "runs" / r / "edit" / it
    H = np.load(ed / "H.npy") if (ed / "H.npy").exists() else np.repeat(np.eye(3)[None], 96, 0)
    t_e = int(json.load(open(R / "runs" / r / "inputs_L" / it / "meta.json"))["t_e"])
    return r, it, ed, H, t_e


def unpack(m):
    return np.unpackbits(m, axis=1)[:, :360 * 640].reshape(-1, 360, 640).astype(bool)


def claim(dst):
    c = Path(str(dst) + ".claim")
    try:
        os.close(os.open(str(c), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        if time.time() - c.stat().st_mtime > 1200:
            c.touch()
            return True
        return False


# ------------------------------------------------------------------ detect (GPU)
def detect():
    import shutil
    import tempfile
    import cv2
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2_video_predictor
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to("cuda").eval()
    pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", str(R / "weights/sam2.1/sam2.1_hiera_large.pt"), device="cuda")
    (O / "bodies").mkdir(parents=True, exist_ok=True)
    for key in clips():
        dst = O / "bodies" / f"{key}.npz"
        if dst.exists() or not claim(dst):
            continue
        r, it, ed, H, t_e = parts(key)
        src = np.load(ed / "src.npy")
        T = len(src)
        z82 = np.unpackbits(np.load(R / f"runs/r82/zones_{r}/{it}.npz")["zone"])[: T * 360 * 640].reshape(T, 360, 640)[11]
        zone11 = cv2.resize(z82.astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST) > 0
        old = np.load(R / f"runs/r51/tracks/orig/{key}__s0.npz")
        out = {k: old[k] for k in old.files}
        oldm = {n.split("__")[0]: unpack(old[n]) for n in old.files if n.endswith("__mask")}
        img = Image.fromarray(src[11])
        with torch.inference_mode():
            inp = proc(images=img, text="object.", return_tensors="pt").to("cuda")
            res = proc.post_process_grounded_object_detection(gd(**inp), threshold=0.25, text_threshold=0.25, target_sizes=[img.size[::-1]])[0]
        boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
        keep = []
        for k in np.argsort(-scores):
            b = boxes[k]
            if (b[2] - b[0]) * (b[3] - b[1]) > 0.4 * W * Hh:
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            if zone11[max(y0, 0):y1, max(x0, 0):x1].mean() < 0.2 if y1 > y0 and x1 > x0 else True:
                continue
            ok = True
            for j in keep:
                c = boxes[j]
                ix = max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1]))
                u = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - ix
                if u > 0 and ix / u > 0.6:
                    ok = False
            for m in oldm.values():  # already tracked (round-51 key / removed)
                bm = np.zeros((360, 640), bool)
                bm[int(b[1] * 360 / Hh):int(b[3] * 360 / Hh), int(b[0] * 640 / W):int(b[2] * 640 / W)] = True
                if m[11].any() and (bm & m[11]).sum() / max(1, (bm | m[11]).sum()) > 0.5:
                    ok = False
            if ok:
                keep.append(int(k))
            if len(keep) >= 12:
                break
        tmp = Path(tempfile.mkdtemp(prefix="r83_"))
        for k in range(T):
            Image.fromarray(src[k]).save(tmp / f"{k:05d}.jpg", quality=95)
        masks = {f"obj{j}": np.zeros((T, 360, 640), bool) for j in range(len(keep))}
        if keep:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True, offload_state_to_cpu=True)
                for j, k in enumerate(keep):
                    pred.add_new_points_or_box(inference_state=st, frame_idx=11, obj_id=j + 1, box=boxes[k].astype(np.float32))
                for rev in (False, True):
                    for fi, oids, lg in pred.propagate_in_video(st, start_frame_idx=11, reverse=rev):
                        for o_, l_ in zip(oids, lg):
                            mm = (l_ > 0).cpu().numpy().squeeze()
                            masks[f"obj{o_ - 1}"][fi] = cv2.resize(mm.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
                pred.reset_state(st)
        shutil.rmtree(tmp, ignore_errors=True)
        for n, m in masks.items():
            ys = [np.nonzero(x) for x in m]
            out[f"{n}__uv"] = np.array([[x[1].mean(), x[0].mean()] if len(x[0]) else [np.nan, np.nan] for x in ys], np.float32)
            out[f"{n}__area"] = m.reshape(T, -1).sum(1).astype(np.float32)
            out[f"{n}__mask"] = np.packbits(m.reshape(T, -1), axis=1)
        np.savez_compressed(dst, **out)
        Path(str(dst) + ".claim").unlink(missing_ok=True)
        print(key, "bodies", sorted({k.split("__")[0] for k in out}), flush=True)


# ------------------------------------------------------------------ predict (CPU)
def load_bodies(key):
    z = np.load(O / "bodies" / f"{key}.npz")
    names = sorted({k.split("__")[0] for k in z.files})
    return {n: {"uv": z[f"{n}__uv"].astype(np.float64) * 1.5, "area": z[f"{n}__area"].astype(np.float64) * 2.25,
                "mask": unpack(z[f"{n}__mask"])} for n in names}


def apply(Hm, p):
    q = Hm @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def inserted(ed):
    import cv2
    src = np.load(ed / "src.npy", mmap_mode="r")
    none = np.load(ed / "none.npy", mmap_mode="r")
    E = np.abs(none[11].astype(np.float32) - src[11].astype(np.float32)).mean(-1) > 30
    E = cv2.morphologyEx(E.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    n, lab = cv2.connectedComponents(E.astype(np.uint8))
    if n > 1:
        sz = [(lab == c).sum() for c in range(1, n)]
        E = lab == 1 + int(np.argmax(sz))
    ys, xs = np.nonzero(E)
    return np.array([xs.mean(), ys.mean()]), float(np.sqrt(len(xs) / np.pi))


def predict():
    import track_physics2d as PH
    import tracks as TR
    (O / "pred").mkdir(parents=True, exist_ok=True)
    r82 = json.load(open(R / "runs/r82/route.json"))
    route = {}
    for key in clips():
        r, it, ed, H, t_e = parts(key)
        B = load_bodies(key)
        T = len(next(iter(B.values()))["uv"])
        inputs, srcimg = {}, {}
        for n, b in B.items():
            uv = b["uv"].copy()
            uv[b["area"] <= 0] = np.nan
            srcimg[n] = uv.copy()
            st = np.array([apply(np.linalg.inv(H[k]), uv[k]) if not np.isnan(uv[k, 0]) else [np.nan, np.nan] for k in range(T)])
            inputs[n] = {"uv": st, "r": TR._radius(b["area"])}
        kind = r82[key]["kind"]
        if kind == "remove":
            if "removed" not in inputs:
                route[key] = {"route": "input", "why": "no removed track"}
                continue
            inputs[TR.INS] = {"op": "delete", "target": "removed", "discs": []}
        else:
            c, rad = inserted(ed)
            inputs[TR.INS] = {"op": "insert", "c": c, "r": rad, "static": True, "discs": []}
        pst = PH.predict(inputs, t_e, T)
        pimg = {n: np.array([apply(H[k], p[k]) if not np.isnan(p[k, 0]) else [np.nan, np.nan] for k in range(T)])
                for n, p in pst.items() if n in B}
        div = []
        for n in pimg:
            if kind == "remove" and n == "removed":
                continue
            s, p = TR.fill(srcimg[n].astype(np.float32)), pimg[n]
            d = np.linalg.norm(np.nan_to_num(p[t_e:] - s[t_e:]), axis=1)
            if np.nanmax(d) > 4.0:
                div.append(n)
        np.savez_compressed(O / "pred" / f"{key}.npz", **{n: v for n, v in pimg.items()})
        route[key] = {"route": "render" if div else "input", "diverging": div, "bodies": sorted(B)}
        print(key, route[key], flush=True)
    json.dump(route, open(O / "route.json", "w"), indent=1)


# ------------------------------------------------------------------ rose (GPU)
def rose():
    import torch
    from PIL import Image
    import r67_rose as RO
    route = json.load(open(O / "route.json"))
    todo = [k for k, v in route.items() if v["route"] == "render" and not (O / "rose" / f"{k}.npz").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    (O / "rose").mkdir(parents=True, exist_ok=True)
    pipe = RO.build()
    from rose.utils.utils import get_video_and_mask
    import cv2
    NF = 97
    for key in todo:
        dst = O / "rose" / f"{key}.npz"
        if dst.exists() or not claim(dst):
            continue
        r, it, ed, H, t_e = parts(key)
        none = np.load(ed / "none.npy")
        T = len(none)
        B = load_bodies(key)
        m = np.zeros((T, 360, 640), bool)
        for n in route[key]["diverging"]:
            m |= B[n]["mask"]
        m[:t_e] = False
        idx = [min(t, T - 1) for t in range(NF)]
        fr = [np.asarray(Image.fromarray(none[k]).resize((832, 480), Image.BICUBIC)) for k in idx]
        mk = [cv2.resize(m[k].astype(np.uint8) * 255, (832, 480), interpolation=cv2.INTER_NEAREST) for k in idx]
        vid_t, mask_t, _, _ = get_video_and_mask(input_video_path=fr, video_length=NF, sample_size=[480, 832], input_mask_path=mk)
        with torch.no_grad():
            res = pipe(prompt="", video=vid_t, mask_video=mask_t, num_frames=NF, num_inference_steps=50,
                       generator=torch.Generator("cuda").manual_seed(42)).videos
        np.savez_compressed(dst, v=RO.to_thwc(res)[:T])
        Path(str(dst) + ".claim").unlink(missing_ok=True)
        print(key, "rose done", flush=True)


# ------------------------------------------------------------------ build (CPU)
def build():
    import cv2
    import r66
    route = json.load(open(O / "route.json"))
    r82k = json.load(open(R / "runs/r82/route.json"))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k41 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    for key, x in route.items():
        if x["route"] != "render":
            continue
        r, it, ed, H, t_e = parts(key)
        od = O / f"inputs_{r}" / it
        if (od / "src.mp4").exists():
            continue
        none = np.load(ed / "none.npy")
        src = np.load(ed / "src.npy")
        T = len(none)
        B = load_bodies(key)
        P = dict(np.load(O / "pred" / f"{key}.npz"))
        bg = r66.rs(np.load(O / "rose" / f"{key}.npz")["v"][:T], W, Hh).astype(np.float32)
        M = {n: np.stack([cv2.resize(B[n]["mask"][k].astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST) > 0 for k in range(T)])
             for n in x["diverging"]}
        prox = none.astype(np.float32).copy()
        zone = np.zeros((T, 360, 640), bool)
        for t in range(t_e, T):
            src_m = np.zeros((Hh, W), bool)
            for n in M:
                src_m |= M[n][t]
            a = cv2.GaussianBlur((cv2.dilate(src_m.astype(np.uint8), k31) > 0).astype(np.float32), (0, 0), 4)[..., None]
            fr = a * bg[t] + (1 - a) * prox[t]
            pasted = np.zeros((Hh, W), bool)
            for n in M:
                p = P[n][t]
                if np.isnan(p[0]):
                    continue
                cand = [q for q in range(T) if M[n][q].sum() > 30 and not np.isnan(B[n]["uv"][q, 0])]
                if not cand:
                    continue
                dd = np.array([np.linalg.norm(B[n]["uv"][q] - p) + (0.0 if q <= t else 0.5) for q in cand])
                u = cand[int(dd.argmin())]
                off = p - B[n]["uv"][u]
                Mtr = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
                dm = cv2.warpAffine(cv2.erode(M[n][u].astype(np.uint8), k3), Mtr, (W, Hh), flags=cv2.INTER_NEAREST)
                im = cv2.warpAffine(src[u].astype(np.float32), Mtr, (W, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                al = cv2.GaussianBlur(dm.astype(np.float32), (0, 0), 1.2)[..., None]
                fr = al * im + (1 - al) * fr
                pasted |= dm > 0
            prox[t] = fr
            zk = cv2.dilate((src_m | pasted).astype(np.uint8), k41)
            zone[t] = cv2.resize(zk, (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        od.mkdir(parents=True, exist_ok=True)
        r66.write(od / "src.mp4", prox.round().clip(0, 255).astype(np.uint8), 24.0, "10")
        L = R / "runs" / r / "inputs_L" / it
        for g in ("none.mp4", "prompt.txt", "meta.json"):
            if not (od / g).exists():
                os.symlink(os.path.realpath(L / g), od / g)
        if r82k[key]["kind"] == "remove":
            (O / f"inputs_{r}_rm").mkdir(parents=True, exist_ok=True)
            if not (O / f"inputs_{r}_rm" / it).exists():
                os.symlink(os.path.realpath(od), O / f"inputs_{r}_rm" / it)
        (O / f"zones_{r}").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(O / f"zones_{r}" / f"{it}.npz", zone=np.packbits(zone.reshape(-1)))
        print(key, "built, zone", round(float(zone[t_e:].mean()), 3), flush=True)


# ------------------------------------------------------------------ assemble (CPU)
def assemble():
    import r51_common as C
    r82 = json.load(open(R / "runs/r82/route.json"))
    r83 = json.load(open(O / "route.json"))
    (O / "Z").mkdir(parents=True, exist_ok=True)
    for key, x in r82.items():
        r, it = key.split("_", 1)
        how = r83.get(key, {}).get("route", x["route"]) if x["route"] == "render" else x["route"]
        for s in ((42, 2, 3) if x["kind"] == "remove" else (42,)):
            dst = O / "Z" / f"{key}__s{s}.npz"
            if dst.exists():
                continue
            if how == "render":
                p = O / f"h3_{r}" / f"{it}__f1_s{s}.npz"
                if not p.exists():
                    print("missing", p, flush=True)
                    continue
                g = np.load(p)["gen"]
            elif how == "minimax":
                g = np.load(C.O / "minimax" / f"{key}__s{s}.npz")["gen"]
            else:  # the INPUT (the edit with the original motion)
                g = np.load(R / "runs" / r / "edit" / it / "none.npy")
            C.save(dst, g, len(g))
    print("assembled", len(list((O / "Z").glob("*.npz"))), flush=True)


if __name__ == "__main__":
    {"detect": detect, "predict": predict, "rose": rose, "build": build, "assemble": assemble}[sys.argv[1]]()
