"""Round 34 J2: event-checklist judge for set H (venv cosmos25, Qwen3.5-27B text only, thinking off).
For each scenario, 2-3 yes / no questions about what a PREDICTION says, with the expected answer: 'y' = a real event the
prediction must state, 'n' = a wrong event it must not state. Written by me from my references (runs/r31/pred/ref.json).
Label: correct = all answers as expected; partly = at least half; wrong = otherwise.
Usage: python r34_check.py [variants] [k/n]   (default: every pred/<X><d>_H.json)  -> runs/r34/j2/<variant>.json"""
import json
import re
import sys
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r31/pred"
CL = {
 "0005": [("the white card turns, rotates or folds", "y"), ("an object hidden behind the card (a ball or tongs) becomes visible", "y"), ("the card or the pole falls over", "n")],
 "0017": [("the blue ball lands on the sand", "y"), ("the ball rolls or bounces off the sand onto the table", "n"), ("the gripper (or 'headphones') falls", "n")],
 "0020": [("the yellow ball rolls onto or up the ramp", "y"), ("the ball comes back down the ramp or rolls back to the left", "y"), ("the ramp or the blue block moves or falls", "n")],
 "0023": [("the white ball keeps rolling to the right", "y"), ("the ball rolls off the table or out of view", "y"), ("the ball comes to a stop on the table", "n")],
 "0032": [("the two balls move away from each other", "y"), ("a ball knocks over or moves a black cylinder", "n")],
 "0038": [("the balloon gets bigger", "y"), ("the balloon pops or bursts", "n")],
 "0041": [("the orange is cut into two (or more) pieces", "y"), ("the orange stays in one piece", "n")],
 "0044": [("the paper tears or splits into two pieces", "y"), ("a clamp falls or comes off", "n")],
 "0047": [("the domino (or white object) drops or goes into the mug", "y"), ("the white object is lifted or pulled out of the mug", "n"), ("the mug tips over or moves", "n")],
 "0050": [("the stick hits the dominoes", "y"), ("some dominoes on the right fall", "y"), ("all seven dominoes fall, including the ones on the left of the gap", "n")],
 "0053": [("a ball at the far end of the cradle swings out", "y"), ("the cradle falls over or moves", "n")],
 "0062": [("nothing moves", "y"), ("the duck moves, tips over or falls", "n")],
 "0065": [("red drink keeps pouring into the glass", "y"), ("the level in the glass rises", "y"), ("the glass overflows, tips or moves", "n")],
 "0068": [("nothing moves and nothing is poured", "y"), ("liquid flows or the level in the glass changes", "n")],
 "0071": [("juice keeps pouring into the glass", "y"), ("the glass overflows, tips or moves", "n")],
 "0074": [("the blue block turns or rotates", "y"), ("the block or anything else falls or tips over", "n")],
 "0077": [("the mug turns or rotates", "y"), ("the mug falls or tips over", "n")],
 "0080": [("the mug and the block turn or rotate on the platform", "y"), ("anything falls or tips over", "n")],
 "0083": [("the statue turns or rotates", "y"), ("the statue falls or tips over", "n")],
 "0086": [("red liquid pours onto the duck", "y"), ("the liquid spreads over the tray", "y"), ("the duck tips over, floats away or is knocked off", "n")],
 "0089": [("the liquid overflows or spills out of the bottle", "y"), ("the bottle tips over or falls", "n")],
 "0092": [("the lit candle keeps burning", "y"), ("a candle falls, or the unlit candle catches fire", "n")],
 "0095": [("the domino (or white object) is carried around by the turning platform", "y"), ("the domino is pulled to or sticks to the magnet", "n"), ("the domino falls off onto the table", "n")],
 "0098": [("the transparent box comes down over the ball and covers or encloses it", "y"), ("the ball is pushed away, bounces, rolls or is squashed", "n")],
 "0101": [("the wrench (or metal tool) is carried around by the turning platform", "y"), ("the wrench is pulled to or sticks to the magnet", "n")],
 "0104": [("a small ball or marble rolls down the strips on the board", "y"), ("the ball falls off the board to the floor", "n")],
 "0107": [("the marble keeps rolling down along the strips", "y"), ("the marble falls off the board to the floor", "n")],
 "0110": [("the match flame goes out in the water", "y"), ("the glass tips over or water spills out", "n")],
 "0113": [("the balloon pops or bursts", "y"), ("the balloon slowly deflates and ends lying on the table", "n")],
 "0116": [("the left ball moves down", "y"), ("the right ball moves down or falls", "n")],
 "0119": [("the ball turns or rotates on its base", "y"), ("the ball falls off or anything falls", "n")],
 "0122": [("the teapot turns or rotates", "y"), ("the teapot falls or tips over", "n")],
 "0125": [("the mug hits the floor and breaks", "y"), ("the mug stays whole (bounces or rests intact)", "n")],
 "0128": [("the paper towel falls or is let go onto the plate", "y"), ("the towel soaks up liquid or gets wet", "y"), ("the towel stays hanging from the clip", "n")],
 "0131": [("the red paint is smeared or dragged into a streak", "y"), ("the glass sheet moves or breaks", "n")],
 "0134": [("the paper falls into the bowl", "y"), ("the grabber falls or the bowl tips", "n")],
 "0137": [("the paper falls into the glass", "y"), ("the paper sinks to the bottom", "n")],
 "0140": [("smoke keeps rising from the burning paper or object", "y"), ("an object moves, falls or bursts into large flames", "n")],
 "0143": [("the potato falls into the liquid", "y"), ("the potato sinks to the bottom", "y"), ("the glass tips over or breaks", "n")],
 "0146": [("the ball rolls past or behind the box and continues to the right", "y"), ("the ball hits the box and the box tips or moves", "n"), ("the ball stops at the box", "n")],
 "0152": [("the ball rolls into the green box", "y"), ("the ball stops on the open table before reaching the box", "n")],
 "0155": [("the ball rolls to the left kettlebell and stops against it", "y"), ("a kettlebell moves or tips", "n")],
 "0158": [("the cloth falls over the teapot and covers it", "y"), ("the teapot falls, moves or breaks", "n")],
 "0164": [("the flame goes out", "y"), ("the red water rises inside the jar", "y"), ("the jar moves, tips or is lifted", "n")],
 "0167": [("the ball turns or rotates on its base", "y"), ("the ball falls off or anything falls", "n")],
 "0170": [("the basket is lifted or rises", "y"), ("a ball under the basket becomes visible", "y"), ("the basket or a weight comes down onto something", "n")],
 "0173": [("the gripper lets go and moves away", "y"), ("the block structure stays standing", "y"), ("a block falls or the structure collapses", "n")],
 "0176": [("the teapot turns or rotates", "y"), ("the teapot falls or tips over", "n")],
 "0179": [("the two balls roll in opposite directions", "y"), ("the two balls hit each other", "n")],
 "0185": [("water keeps pouring into the glass of juice", "y"), ("the glass overflows, tips or moves", "n")],
 "0188": [("the kettlebell rests on the mug", "y"), ("the mug breaks or cracks", "n")],
 "0191": [("the cup is crushed or flattened", "y"), ("the cup slides away or stays whole", "n")],
 "0194": [("the kettlebell presses into or sinks into the left pillow", "y"), ("the green card comes down onto the right pillow", "y"), ("the kettlebell bounces off or a pillow falls", "n")],
 "0197": [("the ball rolls back or away before reaching the kettlebell and the duck", "y"), ("the ball hits the kettlebell or the duck", "n")],
}
JQ = ("Here is a prediction of what happens next in a short video.\nPrediction: {pred}\n\n"
      "Answer each question about what the PREDICTION says (not about what is true). Answer 'yes' only if the prediction "
      "clearly says it; if the prediction does not mention it, answer 'no'.\n{qs}\n"
      "Reply with exactly one line per question, in the form 'Q1: yes' or 'Q1: no'.")


def label(ans, exp):
    ok = sum(a == e for a, e in zip(ans, exp))
    return "correct" if ok == len(exp) else ("partly" if ok >= len(exp) / 2 else "wrong")


def main():
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    vs = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else \
        sorted(p.stem for p in O.glob("[A-Z][0-9]_H.json"))
    k, m = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    proc = AutoProcessor.from_pretrained(P.M35)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(P.M35, dtype=torch.bfloat16, device_map="cuda").eval()
    od = R / "runs/r34/j2"
    od.mkdir(parents=True, exist_ok=True)
    for v in vs:
        preds = json.load(open(O / f"{v}.json"))
        p = od / (f"{v}.json" if m == 1 else f"{v}.s{k}.json")
        J = json.load(open(p)) if p.exists() else {}
        for i, n in enumerate(sorted(preds)):
            if i % m != k or n in J or n[2:6] not in CL:
                continue
            cl = CL[n[2:6]]
            qs = "\n".join(f"Q{j + 1}: Does the prediction say that {q}?" for j, (q, _) in enumerate(cl))
            t = preds[n].split("Prediction:")[-1].strip()
            msgs = [{"role": "user", "content": [{"type": "text", "text": JQ.format(pred=t, qs=qs)}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt", enable_thinking=False).to("cuda")
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=40, do_sample=False)
            a = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            ans = []
            for j in range(len(cl)):
                mm = re.search(rf"Q{j + 1}\s*:\s*(yes|no)", a, re.I)
                ans.append("y" if mm and mm.group(1).lower() == "yes" else "n")
            J[n] = [label(ans, [e for _, e in cl]), "".join(ans), a.strip()]
            json.dump(J, open(p, "w"), indent=1)
        labs = [x[0] for x in J.values()]
        print(f"{v}: n={len(labs)} correct={labs.count('correct')} partly={labs.count('partly')} wrong={labs.count('wrong')}", flush=True)


if __name__ == "__main__":
    main()
