"""Round 31 part A judge (venv cosmos25): Qwen3.5-27B, text only, thinking off, labels each prediction correct / partly /
wrong against the reference.
  H reference: runs/r31/pred/ref.json (hindsight captions after my check and correction).
  R reference: the round-28 meta 'real' (A items); box = the ball is stopped or bounces back at the box; cup = the ball
               knocks the cup over or pushes it away (rounds 28-29 expected outcomes).
Out runs/r31/pred/judge.json {variant_set: {item: [label, reason]}} and a summary table on stdout."""
import json
import re
from pathlib import Path

import torch

R = Path("/path/to/project")
O = R / "runs/r31/pred"
JQ = ("You grade a prediction of what happens next in a short video against what really happened.\n"
      "What really happened: {ref}\nPrediction: {pred}\n"
      "Rules: judge only the physical events (which objects move or change, what hits what, what falls, tips, breaks, "
      "pours, lights up, and the final state). Ignore wording, exact distances and speeds, and extra harmless detail.\n"
      "- correct: every main event of the real outcome is predicted and nothing important that did not happen is predicted.\n"
      "- partly: some main events are right, but another main event is wrong or missing.\n"
      "- wrong: the main event is wrong or missing, or the prediction has things move or change when nothing happened, or "
      "has nothing happen when something did.\n"
      "Answer in one line: LABEL: <correct|partly|wrong> | REASON: <at most 20 words>")
BOX = "The ball rolls into the cardboard box and is stopped by it or bounces back; the box stays in place."
CUP = "The ball rolls into the paper cup and knocks it over or pushes it away."


def pred_text(t):
    return t.split("Prediction:")[-1].strip() if "Prediction:" in t else t.strip()


def main():
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    import sys
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    proc = AutoProcessor.from_pretrained(P.M35)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(P.M35, dtype=torch.bfloat16, device_map="cuda").eval()
    ref = {"H": json.load(open(O / "ref.json")), "R": {}}
    for d in sorted((R / "runs/r28/inputs").iterdir()):
        if d.name.startswith("A_"):
            ref["R"][d.name] = json.load(open(d / "meta.json"))["real"]
        elif d.name.startswith("B_"):
            ref["R"][d.name] = BOX if d.name.startswith("B_box") else CUP
    for s in sorted(O.glob("[A-Z][0-9]_[HR].s*.json")):  # merge shard files from the parallel predictor workers
        main_p = O / (s.name.split(".")[0] + ".json")
        d = json.load(open(main_p)) if main_p.exists() else {}
        d.update(json.load(open(s)))
        json.dump(d, open(main_p, "w"), indent=1)
    out_p = O / "judge.json"
    J = json.load(open(out_p)) if out_p.exists() else {}
    for f in sorted(O.glob("[A-Z][0-9]_[HR].json")):
        key, tag = f.stem, f.stem[-1]
        preds = json.load(open(f))
        J.setdefault(key, {})
        for n, t in preds.items():
            if n in J[key] or n not in ref[tag]:
                continue
            msgs = [{"role": "user", "content": [{"type": "text", "text": JQ.format(ref=ref[tag][n], pred=pred_text(t))}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                           enable_thinking=False).to("cuda")
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=60, do_sample=False)
            a = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            m = re.search(r"LABEL:\s*(correct|partly|wrong)", a, re.I)
            J[key][n] = [m.group(1).lower() if m else "?", a]
            json.dump(J, open(out_p, "w"), indent=1)
        labs = [v[0] for v in J[key].values()]
        print(f"{key}: n={len(labs)} correct={labs.count('correct')} partly={labs.count('partly')} wrong={labs.count('wrong')}"
              f" ({100 * labs.count('correct') / max(1, len(labs)):.0f}% correct)", flush=True)


if __name__ == "__main__":
    main()
