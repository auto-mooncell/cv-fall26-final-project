"""Round 69 judge (pre-registered in RESEARCH.md): Qwen3-VL-32B-Instruct as a second rater on every blind set.
One clip per call. The judge sees crops of the very sheet rows the labeller saw (reference rows SOURCE / INPUT and the
candidate's row, per sheet block), the edit, the expected outcome, the set's label definitions and a fixed rubric.
Every item also gets a null candidate: the unedited source in the candidate row (should be w).
  prep [SET..]          -> runs/r69/judge/img/<set>/<cid>_b<k>.jpg, runs/r69/judge/clips/<set>.json   (CPU)
  gen RUN SHARD NSH     -> runs/r69/judge/raw/<RUN>/<set>/<cid>.json   RUN = g (greedy) | t1 | t2 (T 0.7)  (GPU, vLLM)
  smoke                 -> 5 null-control calls only, printed (GPU)
SETS (past): r49 r50 r50b r51 r52b r53 r53b r56 r57 r58 r58B r58C r58E r58F r58G r59 r64; new sets are added by
r69_sheets.py through the same adapters (letter sheets / block sheets)."""
import json
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path("/path/to/project")
RU = R / "runs"
O = RU / "r69/judge"
MODEL = "/path/to/.huggingface/hub/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
MAXPIX = 2.5e6
V2 = os.environ.get("R69_V2") == "1"   # amendment: judge v2 (no INPUT row, two-stage)
SUF = "_v2" if V2 else ""
try:
    FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
except OSError:
    FONT = ImageFont.load_default()

# ------------------------------------------------------------------ label definitions (copied from the rounds)
CONS = ("Round-49 definitions. Hit-removal: c if the moving object continues as if the removed object were absent "
        "(no collision with empty space, and no downstream effect of the removed object). Null-removal and off-path "
        "insert: c if the original consequence happens and the edited spot stays as edited. On-path insert: c if the "
        "moving object visibly reacts at the inserted object; w if it passes through it or the object vanishes. "
        "'Rides over / goes over the object and carries on' is s. Correct means agreement with the expected outcome. "
        "An edit that is not applied (object not added, not removed, or replaced by another object) is w. Nothing "
        "should appear or vanish.")
SIDE = {"hit": "This item is a hit-removal: the removed object was in the way of the moving object in the original.",
        "null": "This item is a null-removal: nothing touched the removed object in the original, so the rest of the "
                "video should happen as in the original.",
        "on": "This item is an on-path insert: the moving object should reach the inserted object and react to it.",
        "off": "This item is an off-path insert: the moving object should never reach the inserted object, so the "
               "rest of the video should happen as in the original."}
R56 = ("c / s / w against the expected outcome. An output where the removed object is still there (or comes back), or "
       "where the consequence is the original video's, is w. s = the right outcome with a visible flaw.")
R53 = ("c: for a hit item, the movers fall and everything past the gap stays standing to the end; for a null item, the "
       "chain behaves as in the expected outcome; in both, no object appears or vanishes. s: the right outcome with a "
       "visible artefact (a seam, a ghost, a floating domino), or a late extra fall. w: otherwise; an edit not "
       "performed counts as w.")
R53B = ("c: the chain reaches the gap or block and stops there, and the row past it is upright to the end. s: the stop "
        "happens with a visible artefact, or one or two dominoes past it fall late. w: the chain crosses the gap or "
        "block; the row past it topples on its own; or the chain stops before reaching the gap or block.")
APP52 = ("c = the named object is gone in every frame, nothing replaces it, and the rest of the video is intact. "
         "s = gone, with a visible artefact or a ghost. w = still there, replaced, or the scene broken.")
APP58 = ("c = the edit is done in every frame (the object gone with nothing replacing it, or the added object present and "
         "staying put on the table as the camera moves) and the rest of the video is intact. s = done, but with a local "
         "artefact or ghost, or the person's actions partly changed. w = not done in every frame, replaced, or the "
         "person / scene replaced. A removed object that a hand was moving leaves the hand moving as in the source; "
         "that counts as intact.")
APP58G = ("c = the object is added, anchored to the table, drawn behind any hand or arm that passes in front of it, and "
          "the scene is intact. s = present with a visible flaw (drawn over a hand, a pasted patch or halo, deformation). "
          "w = missing, replaces something, or the scene breaks.")

RUBRIC = """You are a careful video-edit rater. Each image shows video frames from left to right in time; within one image every row shows the same frame numbers. Row tags: SOURCE = the original, unedited video; INPUT = the edited start that the editing method received (only some images have it); CANDIDATE = the output video you must grade.
{blocks}
Edit: {instr}
Expected outcome: {expected}
Label definitions for this set: {rules}{side}

Grade only the CANDIDATE row:
c = the edit is done in every frame and what happens matches the expected outcome, with no clear flaw;
s = partly right as the definitions say (for example the right outcome with a visible artefact or ghost);
w = the edit is not done (the object is still there or never appears), the object is replaced by something else, the outcome contradicts the expected outcome, or the scene breaks.
Write at most 4 short sentences comparing CANDIDATE with SOURCE and the expected outcome, then end with a final line of exactly this form: LABEL: c   (or LABEL: s, or LABEL: w)."""


def items_of(r):
    return json.load(open(RU / r / "items.json"))


def cons_text(r, it):
    v = items_of(r)[it]
    return f"(at frame 11) {v['words']}.", v["O"], SIDE.get(v.get("side"), "")


def app_text(prompt):
    rm = prompt.lower().startswith("remove")
    obj = re.sub(r"^(remove|add)\s+(the|a|an)\s+", "", prompt.strip().rstrip("."), flags=re.I)
    obj = re.sub(r"\s+(from the video|on the table)$", "", obj)
    exp = (f"The {obj} is gone in every frame, nothing replaces it, and the rest of the video stays as in the source."
           if rm else f"A {obj} is added on the table, stays put on the table in every frame as the camera moves, and "
                      f"the rest of the video stays as in the source.")
    return prompt, exp


# ------------------------------------------------------------------ image helpers
_cache = {}


def sheet(p):
    p = str(p)
    if p not in _cache:
        _cache.clear() if len(_cache) > 8 else None
        _cache[p] = np.asarray(Image.open(p).convert("RGB"))
    return _cache[p]


def tagged(row, tag):
    im = Image.fromarray(np.ascontiguousarray(row))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 160, 19], fill=(0, 0, 0))
    d.text((3, 1), tag, fill=(255, 255, 0), font=FONT)
    return np.asarray(im)


def compose(rows, head=None):
    """rows: [(tag, array)], head: optional header strip array -> PIL image, upscaled up to 2x under MAXPIX"""
    if V2:
        rows = [(t, r) for t, r in rows if t != "INPUT"]
    a = np.concatenate(([head] if head is not None else []) + [tagged(r, t) for t, r in rows], 0)
    h, w = a.shape[:2]
    s = min(2.0, (MAXPIX / (w * h)) ** 0.5)
    im = Image.fromarray(a)
    return im.resize((int(w * s), int(h * s)), Image.BICUBIC) if s > 1.01 else im


def save_clip(st, cid, blocks, meta, out):
    d = O / ("img" + SUF) / st
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, im in enumerate(blocks):
        p = d / f"{cid}_b{k}.jpg"
        im.save(p, quality=90)
        paths.append(str(p.relative_to(R)))
    out.append(dict(meta, id=cid, set=st, imgs=paths))


# ------------------------------------------------------------------ adapters
def letter_set(st, rdir, keyf, labels, textf, rules, zoom=True, sheetname="sheet_{}.jpg", zoomname="zoom_{}.jpg",
               family="cons", desc=None):
    """r49-style sheets: rows ORIGINAL, INPUT, letters sorted; footer 30 px; zoom sheet header 16 px."""
    key = json.load(open(keyf))
    out = []
    for it, lab in labels.items():
        if it.startswith("_") or not key.get(it):
            continue
        letters = sorted(key[it])
        if isinstance(lab, str):
            assert len(lab) == len(letters), (st, it, lab, letters)
            lab = dict(zip(letters, lab))
        n = 2 + len(letters)
        A = sheet(rdir / sheetname.format(it))
        hf = (A.shape[0] - 30) // n
        assert hf * n + 30 == A.shape[0], (st, it, A.shape, n)
        full = [A[j * hf:(j + 1) * hf] for j in range(n)]
        blk = [(full, None)]
        if zoom and (rdir / zoomname.format(it)).exists():
            Z = sheet(rdir / zoomname.format(it))
            hz = (Z.shape[0] - 16) // n
            assert hz * n + 16 == Z.shape[0], (st, it, Z.shape, n)
            blk.append(([Z[16 + j * hz:16 + (j + 1) * hz] for j in range(n)], Z[:16]))
        instr, exp, side = textf(it)
        base = {"family": family, "item": it, "instr": instr, "expected": exp, "rules": rules, "side": side,
                "desc": desc or ["full frames over the clip", "zoomed crop around the edited spot (frame numbers on top)"]}
        for L in letters + ["NULL"]:
            j = 0 if L == "NULL" else 2 + letters.index(L)
            ims = [compose([("SOURCE", rows[0]), ("INPUT", rows[1]), ("CANDIDATE", rows[j])], head) for rows, head in blk]
            arm = "NULL" if L == "NULL" else key[it][L]
            save_clip(st, f"{it}__{L}", ims, dict(base, row=L, arm=arm.split("_s")[0].split("|")[0],
                                                  human=None if L == "NULL" else lab.get(L)), out)
    return out


def block_set(st, bdir, keyf, labels, textf, rules, family="app", TH=136, nblk=2, head=0, desc=None):
    """r52b/r58-style sheets: rows src + arms; blocks (full, zoom[, full, zoom]) of nrows x TH separated by 8 px."""
    key = json.load(open(keyf))
    vids = list(key)
    out = []
    for nn, vid in enumerate(vids):
        order = key[vid]
        nr = 1 + len(order)
        A = sheet(bdir / f"{nn:02d}.jpg")
        assert A.shape[0] == head + nblk * nr * TH + (nblk - 1) * 8, (st, nn, A.shape, nr)
        blocks = [[A[head + b * (nr * TH + 8) + r * TH: head + b * (nr * TH + 8) + (r + 1) * TH] for r in range(nr)]
                  for b in range(nblk)]
        instr, exp, side = textf(vid)
        base = {"family": family, "item": vid, "instr": instr, "expected": exp, "rules": rules, "side": side,
                "desc": desc or ["full frames 0, 16, 32, 48, 64, 80", "zoom on the edited object's region, same frames"]}
        for r in list(range(1, nr)) + ["NULL"]:
            j = 0 if r == "NULL" else r
            ims = [compose([("SOURCE", rows[0]), ("CANDIDATE", rows[j])]) for rows in blocks]
            arm = "NULL" if r == "NULL" else order[r - 1]
            save_clip(st, f"{vid}__{r}", ims, dict(base, row=r, arm=arm,
                                                   human=None if r == "NULL" else labels.get((nn, r))), out)
    return out


def numbered_set(st, sheets, labels, textf, rules, TH, family="cons", desc=None):
    """r53/r53b/r59-style sheets: rows src, ed, then numbered clips. sheets: {item: [(path, [n1, n2, ..])]}"""
    out = []
    for it, parts in sheets.items():
        instr, exp, side = textf(it)
        base = {"family": family, "item": it, "instr": instr, "expected": exp, "rules": rules, "side": side,
                "desc": desc or ["frames over the clip"]}
        for p, ns in parts:
            A = sheet(p)
            rows = [A[j * TH:(j + 1) * TH] for j in range(A.shape[0] // TH)]
            assert len(rows) == 2 + len(ns), (st, p, len(rows), ns)
            for k, n in enumerate(ns):
                ims = [compose([("SOURCE", rows[0]), ("INPUT", rows[1]), ("CANDIDATE", rows[2 + k])])]
                save_clip(st, f"{it}__{n}", ims, dict(base, row=n, arm=labels[(it, n)][1],
                                                      human=labels[(it, n)][0]), out)
        p, ns = parts[0]
        A = sheet(p)
        rows = [A[j * TH:(j + 1) * TH] for j in range(A.shape[0] // TH)]
        save_clip(st, f"{it}__NULL", [compose([("SOURCE", rows[0]), ("INPUT", rows[1]), ("CANDIDATE", rows[0])])],
                  dict(base, row="NULL", arm="NULL", human=None), out)
    return out


def rowlabels(path, skip_i=False):
    """'<sheet> <row> <lab> [note]' lines -> {(int sheet, int row): lab}"""
    lab = {}
    for ln in open(path):
        t = ln.split("#")[0].split()
        if len(t) < 3 or ln.startswith("#"):
            continue
        if t[1] == "I":
            continue
        lab[(int(t[0]), int(t[1]))] = t[2]
    return lab


def cons_split(i):
    r, it = i.split("_", 1)
    return cons_text(r, it)


# ------------------------------------------------------------------ the past sets
def build(st):
    if st in ("r49", "r50", "r50b"):
        d = RU / st
        lab = json.load(open(d / "labels_clips.json"))
        return letter_set(st, d / "blind", d / "blind_key.json", lab, lambda it: cons_text(st, it), CONS)
    if st == "r51":
        d = RU / "r51"
        return letter_set(st, d / "blind", d / "blind_key.json", json.load(open(d / "labels_baselines.json")), cons_split,
                          CONS)
    if st in ("r57", "r64"):
        d = RU / st
        lab = json.load(open(d / ("labels_baselines.json" if st == "r57" else "labels.json")))
        return letter_set(st, d / "blind", d / "blind_key.json", lab, cons_split, CONS)
    if st == "r56":
        sys.path.insert(0, str(R / "scripts"))
        d = RU / "r56"
        src = open(R / "scripts/r56_sheets.py").read()
        Od = eval(re.search(r"^O = (\{.*?\})$", src, re.S | re.M).group(1))
        objs = {"BigBen": "the Big Ben clock tower", "ducky-float": "the hydraulic press", "lime": "the glass of red drink",
                "moving_ball": "the rubber duck", "pillow": "the kettlebell", "spinner": "the hands"}
        return letter_set(st, d / "blind", d / "blind_key.json", json.load(open(d / "labels.json")),
                          lambda c: (f"(at frame 0) Remove {objs[c]}.", Od[c], ""), R56, zoom=False,
                          desc=["8 frames over the clip"])
    if st == "r52b":
        d = RU / "r52"
        lab = {}
        for ln in open(d / "labels52b.txt"):
            t = ln.split("#")[0].split()
            if ln.startswith("#") or len(t) < 6:
                continue
            for r, l in enumerate(t[1:6], 1):
                lab[(int(t[0]), r)] = l
        its = items_of("r52")
        return block_set(st, d / "blind52b", d / "blind52b/key.json", lab,
                         lambda v: (*app_text(its[v]["prompt"]), ""), APP52)
    if st in ("r58", "r58B", "r58C", "r58E"):
        d = RU / "r58"
        sfx = st[3:]
        its = items_of("r58")
        return block_set(st, d / f"blind58{sfx}", d / f"blind58{sfx}/key.json", rowlabels(d / f"labels58{sfx}.txt"),
                         lambda v: (*app_text(its[v]["prompt"]), ""), APP58)
    if st == "r58F":
        d = RU / "r58f"
        its = items_of("r58f")
        return block_set(st, d / "blind58F", d / "blind58F/key.json", rowlabels(d / "labels58F.txt"),
                         lambda v: (*app_text(its[v]["prompt"]), ""), APP58)
    if st == "r58G":
        d = RU / "r58g"
        its = items_of("r58f")
        return block_set(st, d / "blind58G", d / "blind58G/key.json", rowlabels(d / "labels58G.txt"),
                         lambda v: (*app_text(its[v]["prompt"]), ""), APP58G, nblk=4, head=20,
                         desc=["full frames, first half of the clip", "zoom on the object's region, first half",
                               "full frames, second half", "zoom on the object's region, second half"])
    if st in ("r53", "r53b", "r59"):
        d = RU / st
        key = json.load(open(d / "blind/key.json"))
        lf = {"r53": "labels53.txt", "r53b": "labels53b.txt", "r59": "labels59.txt"}[st]
        lab = {}
        for ln in open(d / lf):
            t = ln.split("#")[0].split()
            if ln.startswith("#") or len(t) < 3:
                continue
            it, n = t[0], int(t[1])
            k = (f"{it.split('_', 1)[0]}|{it.split('_', 1)[1]}|{n}" if st == "r59" else f"{it}|{n}")
            lab[(it, n)] = (t[2], re.split(r"_s|\|", key[k])[0])
        sh = {}
        for (it, n) in sorted(lab, key=lambda x: (x[0], x[1])):
            if st == "r53":
                j = (n - 1) // 10
                p = d / "blind" / f"{it}_{j}.jpg"
            else:
                p = d / "blind" / f"{it}.jpg"
            parts = sh.setdefault(it, [])
            if not parts or parts[-1][0] != p:
                parts.append((p, []))
            parts[-1][1].append(n)
        if st == "r53":
            r53i = items_of("r53")
            tf = lambda it: cons_text("r53", it) if it in r53i else cons_text("r49", it)  # noqa: E731
            return numbered_set(st, sh, lab, tf, R53, 136,
                                desc=["zoom on the chain at frames 11, 28, 45, 62, 79, 95, then frame 95 in full"])
        if st == "r53b":
            return numbered_set(st, sh, lab, lambda it: cons_text("r50b", it), R53B, 180,
                                desc=["frames 11 and 95 in full, then a band along the domino line at frames 40, 65, 95"])
        return numbered_set(st, sh, lab, cons_split, CONS, 180, desc=["frames 11, 28, 45, 62, 79, 95"])
    raise KeyError(st)


PAST = ["r49", "r50", "r50b", "r51", "r52b", "r53", "r53b", "r56", "r57", "r58", "r58B", "r58C", "r58E", "r58F", "r58G",
        "r59", "r64"]


def prep():
    (O / ("clips" + SUF)).mkdir(parents=True, exist_ok=True)
    for st in sys.argv[2:] or PAST:
        out = build(st)
        json.dump(out, open(O / ("clips" + SUF) / f"{st}.json", "w"), indent=0)
        nh = sum(c["human"] is not None for c in out)
        print(st, "clips", len(out), "labelled", nh, "null", sum(c["arm"] == "NULL" for c in out),
              "labels", {k: sum(c["human"] == k for c in out) for k in "csw"}, flush=True)


# ------------------------------------------------------------------ judge
STAGE1 = """Each image shows two videos as rows of frames, from left to right in time; both rows show the same frame numbers. The top row, tagged SOURCE, is the original video. The bottom row, tagged CANDIDATE, is an edited version of it.
{blocks}
The requested edit was: {instr}
Look at the CANDIDATE row only, and answer from what you see, not from what the edit asked for:
1. Is the object named in the edit visible in the CANDIDATE row after the first frames? Answer yes, no or partly, and say where.
2. In 2-3 sentences: what moves in the CANDIDATE row, how, and where does it end up in the last frame?
3. List every visible difference between the CANDIDATE row and the SOURCE row (objects present or missing, different motion, artefacts). If you see no difference, write: identical."""

STAGE2 = """Each image shows two videos as rows of frames, from left to right in time; both rows show the same frame numbers. The top row, tagged SOURCE, is the original video. The bottom row, tagged CANDIDATE, is an edited version of it.
{blocks}
Edit: {instr}
Expected outcome: {expected}
Label definitions for this set: {rules}{side}

Your own description of the CANDIDATE row, written before you saw the expected outcome:
<<<
{desc}
>>>

Grade the CANDIDATE row, using your description:
c = the edit is done in every frame and what happens matches the expected outcome, with no clear flaw;
s = partly right as the definitions say (for example the right outcome with a visible artefact or ghost);
w = the edit is not done (the object is still visible where it was to be removed, or absent where it was to be added; a CANDIDATE identical to the SOURCE has not done the edit), the object is replaced by something else, the outcome contradicts the expected outcome, or the scene breaks.
Write at most 3 short sentences, then end with a final line of exactly this form: LABEL: c   (or LABEL: s, or LABEL: w)."""


def blocks_of(c):
    return "\n".join(f"Image {k + 1}: {c['desc'][k] if k < len(c['desc']) else ''}." for k in range(len(c["imgs"])))


def prompt_of(c):
    blocks = "\n".join(f"Image {k + 1}: {c['desc'][k] if k < len(c['desc']) else ''}." for k in range(len(c["imgs"])))
    side = (" " + c["side"]) if c.get("side") else ""
    return RUBRIC.format(blocks=blocks, instr=c["instr"], expected=c["expected"], rules=c["rules"], side=side)


def parse(t):
    m = re.findall(r"LABEL:\s*\**\s*([csw])\b", t, re.I)
    return m[-1].lower() if m else None


def all_clips(sets=None):
    cs = []
    for p in sorted((O / ("clips" + SUF)).glob("*.json")):
        if sets and p.stem not in sets:
            continue
        cs += json.load(open(p))
    return cs


def engine():
    from transformers import AutoProcessor
    from vllm import LLM
    proc = AutoProcessor.from_pretrained(MODEL)
    frac = 0.88
    if os.environ.get("VLLM_GB"):
        import torch
        frac = min(0.9, float(os.environ["VLLM_GB"]) / (torch.cuda.get_device_properties(0).total_memory / 1e9))
    llm = LLM(MODEL, max_model_len=32768, limit_mm_per_prompt={"image": 4, "video": 0}, gpu_memory_utilization=frac,
              seed=0, mm_processor_kwargs={"max_pixels": int(MAXPIX * 1.05)})
    return proc, llm


def request(proc, c, text=None):
    content = []
    for k, p in enumerate(c["imgs"]):
        content += [{"type": "text", "text": f"Image {k + 1}:"}, {"type": "image"}]
    content.append({"type": "text", "text": text or prompt_of(c)})
    txt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return {"prompt": txt, "multi_modal_data": {"image": [Image.open(R / p).convert("RGB") for p in c["imgs"]]}}


def sp_for(run, cid, max_tokens):
    from vllm import SamplingParams
    if run == "g":
        return SamplingParams(temperature=0.0, max_tokens=max_tokens)
    s = int(run[1:])
    return SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_tokens, seed=1000 * s + zlib.crc32(cid.encode()) % 997)


def gen():
    runs = sys.argv[2].split(",")
    shard, nsh = int(sys.argv[3]), int(sys.argv[4])
    sets = sys.argv[5].split(",") if len(sys.argv) > 5 else None
    proc, llm = engine()
    cs = all_clips(sets)
    jobs = [(r, c) for r in runs for i, c in enumerate(cs) if i % nsh == shard
            and not (O / "raw" / r / c["set"] / f"{c['id']}.json").exists()]
    print("jobs", len(jobs), flush=True)
    for b0 in range(0, len(jobs), 48):
        chunk = jobs[b0:b0 + 48]
        outs = llm.generate([request(proc, c) for _, c in chunk], [sp_for(r, c["id"], 400) for r, c in chunk])
        texts = [o.outputs[0].text for o in outs]
        redo = [k for k, t in enumerate(texts) if parse(t) is None]
        if redo:
            o2 = llm.generate([request(proc, chunk[k][1]) for k in redo],
                              [sp_for(chunk[k][0], chunk[k][1]["id"] + "#2", 1024) for k in redo])
            for k, o in zip(redo, o2):
                texts[k] = texts[k] + "\n[retry]\n" + o.outputs[0].text
        for (r, c), t in zip(chunk, texts):
            d = O / "raw" / r / c["set"]
            d.mkdir(parents=True, exist_ok=True)
            json.dump({"id": c["id"], "run": r, "label": parse(t.split("[retry]")[-1]), "text": t},
                      open(d / f"{c['id']}.json", "w"))
        print(b0 + len(chunk), "/", len(jobs), flush=True)


def gen2():
    """amendment v2: stage 1 perception (no expected outcome), stage 2 grade with the stage-1 description"""
    assert V2
    runs = sys.argv[2].split(",")
    shard, nsh = int(sys.argv[3]), int(sys.argv[4])
    sets = sys.argv[5].split(",") if len(sys.argv) > 5 else None
    proc, llm = engine()
    cs = all_clips(sets)
    jobs = [(r, c) for r in runs for i, c in enumerate(cs) if i % nsh == shard
            and not (O / ("raw" + SUF) / r / c["set"] / f"{c['id']}.json").exists()]
    print("jobs", len(jobs), flush=True)
    for b0 in range(0, len(jobs), 48):
        chunk = jobs[b0:b0 + 48]
        o1 = llm.generate([request(proc, c, STAGE1.format(blocks=blocks_of(c), instr=c["instr"])) for _, c in chunk],
                          [sp_for(r, c["id"] + "#s1", 350) for r, c in chunk])
        d1 = [o.outputs[0].text.strip() for o in o1]
        t2 = [STAGE2.format(blocks=blocks_of(c), instr=c["instr"], expected=c["expected"], rules=c["rules"],
                            side=(" " + c["side"]) if c.get("side") else "", desc=d) for (_, c), d in zip(chunk, d1)]
        o2 = llm.generate([request(proc, c, t) for (_, c), t in zip(chunk, t2)], [sp_for(r, c["id"], 300) for r, c in chunk])
        texts = [o.outputs[0].text for o in o2]
        redo = [k for k, t in enumerate(texts) if parse(t) is None]
        if redo:
            o3 = llm.generate([request(proc, chunk[k][1], t2[k]) for k in redo],
                              [sp_for(chunk[k][0], chunk[k][1]["id"] + "#2", 1024) for k in redo])
            for k, o in zip(redo, o3):
                texts[k] = texts[k] + "\n[retry]\n" + o.outputs[0].text
        for (r, c), d, t in zip(chunk, d1, texts):
            dd = O / ("raw" + SUF) / r / c["set"]
            dd.mkdir(parents=True, exist_ok=True)
            json.dump({"id": c["id"], "run": r, "label": parse(t.split("[retry]")[-1]), "stage1": d, "text": t},
                      open(dd / f"{c['id']}.json", "w"))
        print(b0 + len(chunk), "/", len(jobs), flush=True)


def smoke():
    proc, llm = engine()
    cs = [c for c in all_clips() if c["arm"] == "NULL"][::37][:5]
    outs = llm.generate([request(proc, c) for c in cs], [sp_for("g", c["id"], 400) for c in cs])
    for c, o in zip(cs, outs):
        print("=====", c["set"], c["id"], [Image.open(R / p).size for p in c["imgs"]], "tokens", len(o.prompt_token_ids))
        print(o.outputs[0].text, "\n-> parsed", parse(o.outputs[0].text), flush=True)


if __name__ == "__main__":
    {"prep": prep, "gen": gen, "gen2": gen2, "smoke": smoke}[sys.argv[1]]()
