"""Round 55 (PCVE-RigidBench, 129 edits) inputs for H3.
  vlm      (cosmos25)   Qwen3-VL-32B: DELETE object box on source frame t_e; Qwen3.5-27B is not needed for boxes.
           Qwen3-VL-32B also writes the frame-0 scene caption and the layer text (8 source frames + the instruction)
           -> runs/r55/vlm.json
  qedit    (artref312)  DELETE: Qwen-Image-2.1 removes the boxed object at frame t_e -> runs/r55/qedit/<id>.png
  inputs   (cosmos25)   runs/r55/inputs_{S,L}/<id>/{none.mp4, src.mp4, prompt.txt, meta.json}: 96 frames at 960x544;
                        none = source with the edit at frames >= t_e (DELETE: the Qwen-Image edit inside the dilated box,
                        static; ADD: the GT-edited frame t_e's changed pixels, static); prompts S = caption + instruction,
                        L = caption + layer text; meta t_e for the f1 feeding (pins [0, t_e] to the end of its latent group)
t_e = applies_from_frame - 1 (0 for whole-clip edits). id = <scene>__<case_id>."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/path/to/project")
O = R / "runs/r55"
B = R / "data/benchmarks/PCVE-RigidBench-full"
sys.path.insert(0, str(R / "scripts"))
W, H = 960, 544
CAP = ("Describe this scene for a video generator in 1-2 plain sentences: the setting and every object with its colour and "
       "position. Do not describe motion or the camera.")


def edits():
    m = json.load(open(B / "benchmark_manifest.json"))
    names = {}
    for s in m.get("sources", []):
        for ob in s.get("editable_objects", []):
            names[(s.get("source_case_id") or s.get("case_id"), ob["object_id"])] = ob["en"]
    out = {}
    for e in m["edits"]:
        i = f"{e['scene']}__{e['case_id']}"
        out[i] = dict(e, t_e=max(0, int(e.get("applies_from_frame", 1)) - 1),
                      obj_en=names.get((e["source_case_id"], e.get("object_id")), str(e.get("object_id", "")).replace("_", " ")),
                      instruction=e["prompts"]["quantitative"]["en"])
    return out


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def small(v):
    return np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.BICUBIC)) for f in v])


def vlm():
    import r31_predict as P
    p = O / "vlm.json"
    out = json.load(open(p)) if p.exists() else {}
    m = None
    for i, e in edits().items():
        if i in out:
            continue
        if m is None:
            m = P.VLM("qwen3vl")
        s = small(read(B / e["source_video"]))
        r = {}
        r["caption"] = m.ask([Image.fromarray(s[0])], CAP, max_new=100)
        if e["edit_kind"] == "DELETE":
            t = m.ask([Image.fromarray(s[e["t_e"]])], f'Output only the bounding box of the {e["obj_en"]} in this image as '
                      'JSON: {"bbox_2d": [x1, y1, x2, y2]} (0-1000 coordinates).', max_new=60)
            g = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", t)
            r["bbox"] = [round(float(g.group(k + 1)) * (W if k % 2 == 0 else H) / 1000) for k in range(4)] if g else None
        ks = np.round(np.linspace(0, 95, 8)).astype(int)
        r["layer"] = m.ask([Image.fromarray(s[k]).resize((640, 363)) for k in ks],
                           f'These are 8 frames, in time order, of a 4-second simulated video. An edit is applied: "{e["instruction"]}" '
                           "Write 1-3 plain sentences describing what physically happens in the EDITED video: which objects "
                           "move differently from the original, how (direction, speed, whether they hit, stop, bounce, fall or "
                           "slide), and where they end up. Use the object names. Do not mention the edit or the original.",
                           max_new=160)
        out[i] = r
        json.dump(out, open(p, "w"), indent=1)
        print(i, e["edit_kind"], r.get("bbox"), "|", r["layer"][:150], flush=True)


def qedit():
    import torch
    import r37_run as R37
    from diffusers import QwenImage21Pipeline
    vl = json.load(open(O / "vlm.json"))
    d = O / "qedit"
    d.mkdir(parents=True, exist_ok=True)
    pipe = None
    for i, e in edits().items():
        if e["edit_kind"] != "DELETE" or (d / f"{i}.png").exists() or not vl.get(i, {}).get("bbox"):
            continue
        if pipe is None:
            pipe = QwenImage21Pipeline.from_pretrained(R37.QI, torch_dtype=torch.bfloat16).to("cuda")
            pipe.set_progress_bar_config(disable=True)
        import cv2
        cap = cv2.VideoCapture(str(B / e["source_video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, e["t_e"])
        fr = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB)
        big = Image.fromarray(fr).resize((1280, 720), Image.LANCZOS)
        k = 1280 / W
        b = vl[i]["bbox"]
        ImageDraw.Draw(big).rectangle([b[0] * k, b[1] * k, b[2] * k, b[3] * k], outline=(255, 0, 0), width=4)
        out = pipe(prompt=f"Remove the {e['obj_en']} inside the red rectangle and show the surface behind it there." + R37.KEEP,
                   image=big, num_inference_steps=40, generator=torch.Generator("cuda").manual_seed(42)).images[0]
        out.convert("RGB").resize((W, H), Image.LANCZOS).save(d / f"{i}.png")
        print("qedit", i, flush=True)


def inputs():
    import cv2
    import r30_inputs as R30
    vl = json.load(open(O / "vlm.json"))
    vm = None
    for i, e in edits().items():
        if i not in vl:
            continue
        s = small(read(B / e["source_video"]))
        te = e["t_e"]
        n = s.copy()
        if e["edit_kind"] == "DELETE":
            p = O / "qedit" / f"{i}.png"
            if not p.exists():
                continue
            ed = np.asarray(Image.open(p).convert("RGB"))
            b = vl[i]["bbox"]
            m = np.zeros((H, W), np.uint8)
            m[max(0, b[1] - 8):b[3] + 8, max(0, b[0] - 8):b[2] + 8] = 1
            m = cv2.GaussianBlur(m.astype(np.float32), (9, 9), 0)[..., None]
            n[te:] = (m * ed + (1 - m) * s[te:]).round().clip(0, 255).astype(np.uint8)
        elif e["edit_kind"] == "ADD":
            gt = small(read(B / e["edited_video"]))
            m = (np.abs(gt[te].astype(np.int16) - s[te].astype(np.int16)).max(-1) > 25).astype(np.uint8)
            m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8)) > 0
            n[te:][:, m] = gt[te][m]
        cap = vl[i]["caption"]
        if e["edit_kind"] in ("DELETE", "ADD"):   # amendment 3: caption the edited frame H3 is given, not the source frame
            if "caption_edit" not in vl[i]:
                if vm is None:
                    import r31_predict as P
                    vm = P.VLM("qwen3vl")
                vl[i]["caption_edit"] = vm.ask([Image.fromarray(n[te])], CAP, max_new=100)
                json.dump(vl, open(O / "vlm.json", "w"), indent=1)
            cap = vl[i]["caption_edit"]
        for arm, text in (("S", e["instruction"]), ("L", vl[i]["layer"])):
            d = O / f"inputs_{arm}" / i
            d.mkdir(parents=True, exist_ok=True)
            R30.write(d / "none.mp4", n)
            R30.write(d / "src.mp4", s)
            (d / "prompt.txt").write_text(cap.strip() + " " + text.strip())
            json.dump({"pair": i, "t_e": te, "frames": 96, "arm": f"r55 {arm}", "kind": e["edit_kind"]}, open(d / "meta.json", "w"))
        print("inputs", i, e["edit_kind"], "t_e", te, flush=True)


if __name__ == "__main__":
    {"vlm": vlm, "qedit": qedit, "inputs": inputs}[sys.argv[1]]()
