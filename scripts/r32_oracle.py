"""Round 32 T1-T3: oracle scene lines for set H, written by me from the input frames only (window frame 0 and the switch frame
in runs/r31/hsheets). They state objects and what is moving right now, never what happens next. Hidden objects that are not
visible in the input (0005, 0104, 0170) are not mentioned. Same sentence form as the VLM scene lines in pred/scene.json.
Usage (venv cosmos25): python r32_oracle.py T1|T2 [k/n]   T1 = A0 prompt + 6 frames + oracle line (Qwen3.5-27B)
                                                           T2 = A0 prompt, text only (no frames) + oracle line (Qwen3.5-27B)
       (venv with gpt-oss) python r32_oracle.py T3 [k/n]   T3 = T2 with gpt-oss-120b (reasoning medium)
Out runs/r31/pred/<T>_H.json (shards <T>_H.s<k>.json), judged by scripts/r31_judge.py."""
import json
import sys
from pathlib import Path

ORACLE = {
 "0005": "A fixed camera films a wooden table with a white card standing upright on a black circular turntable, and a silver pole with a black grip coming down from above behind the card; nothing visible is moving.",
 "0017": "A fixed camera films a wooden table with a pile of green kinetic sand; a blue gripper above it has just let go of a blue tennis ball, which is falling toward the sand.",
 "0020": "A fixed camera films a light wooden table with a black cylinder on the left and a cardboard ramp propped on a blue block on the right; a yellow tennis ball is rolling from left to right toward the ramp.",
 "0023": "A fixed camera films a living room with a yellow sofa and a light coffee table; a black cylinder sits at the left end of the table and a white ball is rolling from left to right across the table.",
 "0032": "A fixed camera films a light wooden table with black cylinders at both ends; a blue ball and a yellow ball have just met near the middle and are now moving apart, the blue ball toward the left and the yellow ball toward the back right.",
 "0038": "A fixed camera films a black balloon fixed on a thin stand above a green pump on a dark chair, against a plain wall; the balloon is slowly getting bigger.",
 "0041": "A fixed camera films a glass cutting board with half an orange on it; a knife blade is pressed vertically into the middle of the orange half and is moving down.",
 "0044": "A fixed camera films a wooden table where a sheet of green paper is stretched and twisted between two black-and-blue clamps that are pulling it apart.",
 "0047": "A fixed camera films a wooden table with a blue mug full of dark juice; a blue gripper above it has just let go of a white domino, which is dropping into the mug.",
 "0050": "A fixed camera films a wooden table with a row of seven standing dominoes (black and white) with a gap after the fourth from the left, and a black turntable on the right with a wooden stick attached; the turntable is turning and swinging the stick toward the right end of the row.",
 "0053": "A fixed camera films a wooden table with a Newton's cradle of five steel balls and blue-handled pliers on the left; the leftmost ball has been pulled out and released and is swinging toward the others.",
 "0062": "A fixed camera films a yellow rubber duck on a wooden table against a plain wall; nothing is moving.",
 "0065": "A fixed camera films a glass dispenser of red drink on a woven stand with a clear glass under its tap; red drink is pouring from the tap into the glass, which is about a third full.",
 "0068": "A fixed camera films a glass dispenser of red drink on a woven stand with a glass half full of red drink in front of it; the tap is closed and nothing is moving.",
 "0071": "A fixed camera films a glass dispenser of amber juice on a woven stand with a clear glass of water under its tap; amber juice is pouring from the tap into the water.",
 "0074": "A fixed camera films a dark room where a spotlight lights a blue block standing on a black turntable on a table, casting its shadow on the wall; the turntable is turning slowly with the block on it.",
 "0077": "A fixed camera films a dark room where a spotlight lights a yellow mug on a black turntable on a table, casting its shadow on the wall; the turntable is turning slowly with the mug on it.",
 "0080": "A fixed camera films a dark room where a spotlight lights a yellow mug and a blue block on a black turntable, casting shadows on the wall; the turntable is turning slowly with both on it.",
 "0083": "A fixed camera films a dark room where a spotlight lights a white statue of a kneeling woman on a black turntable, casting a large shadow on the wall; the turntable is turning slowly with the statue on it.",
 "0086": "A fixed camera films a black baking tray with a yellow rubber duck in its middle, and a red bottle with a blue spout held upside down above the duck; red liquid has just started to pour from the spout onto the duck.",
 "0089": "A fixed camera films a black baking tray with a clear bottle on it that is filled to the brim with red liquid, and a red container with a blue spout above the bottle; red liquid is still pouring from the spout into the full bottle.",
 "0092": "A fixed camera films two red candles in brass candlesticks on a wooden table; the left candle is lit and its flame is burning, the right one is unlit.",
 "0095": "A fixed camera films a wooden table with a magnet with a purple ribbon on the left and a black turntable on the right; a white domino lies on the turntable, which is turning and carrying the domino along its edge near the magnet.",
 "0098": "A fixed camera films a yellow smiley ball on a wooden table and an open-bottomed transparent box hanging on a chain above it; the box is being lowered toward the ball.",
 "0101": "A fixed camera films a wooden table with a magnet with a purple ribbon on the left and a black turntable on the right; a metal wrench lies on the turntable, which is turning and carrying the wrench along its edge near the magnet.",
 "0104": "A fixed camera films a white board with coloured tape strips set at angles as a marble run (green curve at the top, blue, purple, striped and green strips below, a purple holder near the middle); nothing is moving.",
 "0107": "A fixed camera films a white board with coloured tape strips set at angles as a marble run; a small yellow marble is rolling down along one of the upper strips.",
 "0110": "A fixed camera films a clear glass of water on a wooden table; a burning match held from above is being lowered, and its lit tip is now at the water surface inside the glass.",
 "0113": "A fixed camera films a large black balloon on a wooden table and a black turntable on the right with a long match taped to it; the turntable is turning, and the burning match tip is touching the side of the balloon.",
 "0116": "A fixed camera films a room corner with a mirror; two orange tennis balls hang on orange cords from metal clips; the left ball is moving downward a little, the right one is still.",
 "0119": "A fixed camera films a yellow tennis ball with a smiley face on a black turntable in front of a mirror that shows its reflection; the turntable is turning slowly with the ball on it.",
 "0122": "A fixed camera films a colourful teapot on a black turntable next to a mirror that shows its reflection; the turntable is turning slowly with the teapot on it.",
 "0125": "A fixed camera films a white wall with a blue strap hanging from above and a grey brick on a wooden floor below; a yellow ceramic mug has just come off the strap and is falling toward the floor next to the brick.",
 "0128": "A fixed camera films a white plate of blue liquid on a wooden table; a sheet of paper towel hanging from an orange clip has been lowered so its bottom edge stands in the liquid.",
 "0131": "A fixed camera films a glass sheet on a table with a small red paint dot on it; a paintbrush fixed to an arm on a black turntable on the right is sweeping from left to right and its bristles are on the paint dot.",
 "0134": "A fixed camera films a clear glass bowl of water on a wooden table; an orange-and-black grabber above it has just opened and a crumpled ball of white paper is falling from it toward the bowl.",
 "0137": "A fixed camera films a tall glass of blue water on a wooden table; blue tongs above it have just let go of a crumpled white paper, which is falling into the glass.",
 "0140": "A fixed camera films a glass plate on a wooden table with a small piece of crumpled paper on it that is burning slowly and giving off smoke; only the smoke is moving.",
 "0143": "A fixed camera films a tall glass of blue water on a wooden table; blue tongs above it have just let go of a potato, which is falling into the glass.",
 "0146": "A fixed camera films a light wooden table with a white open box standing in the middle; a grey ball has just rolled in from the left and is rolling to the right toward the box.",
 "0152": "A fixed camera films a light wooden table with a black cylinder on the left and a green box on the right; a brown ball is rolling from left to right toward the box.",
 "0155": "A fixed camera films a wooden table with two black kettlebells against a wall with a mirror; a yellow tennis ball is rolling in from the front right toward the left kettlebell.",
 "0158": "A fixed camera films a colourful teapot on a wooden table in front of a hanging white silk cloth; the cloth has started to move.",
 "0164": "A fixed camera films a glass bowl of red water with a pink block standing in it and a burning match on top of the block, all covered by an upside-down glass jar whose rim is under the water; the flame is getting smaller.",
 "0167": "A fixed camera films a yellow tennis ball with a smiley face on a black turntable on a wooden table; the turntable is turning slowly with the ball on it.",
 "0170": "A fixed camera films a woven basket upside down on a wooden table, with a chain from above hooked to its top.",
 "0173": "A fixed camera films a wooden table with an arch of blocks (red and yellow legs, blue top) and a pink block standing upright on top of it, held at its top by a black-and-blue gripper.",
 "0176": "A fixed camera films a colourful teapot on a black turntable on a wooden table; the turntable is turning slowly with the teapot on it.",
 "0179": "A fixed camera films a light wooden table in front of a yellow couch with black cylinders at both ends; a brown ball is rolling from right to left along the back of the table and a grey ball is rolling from left to right along the front.",
 "0185": "A fixed camera films a glass dispenser of clear water on a woven stand with a glass of orange juice under its tap; water is pouring from the tap into the juice.",
 "0188": "A fixed camera films a yellow ceramic mug on a wooden table and a black 30 LB kettlebell hanging on a cable above it; the kettlebell is being lowered and has just touched the top of the mug.",
 "0191": "A fixed camera films an upside-down white paper cup on a wooden table and a black 30 LB kettlebell hanging on a cable above it; the kettlebell is being lowered and has just touched the cup.",
 "0194": "A fixed camera films two white pillows side by side on a bench; a black kettlebell hanging on a cable is being lowered toward the left pillow and a green card on a stick is being lowered toward the right pillow.",
 "0197": "A fixed camera films a light coffee table in front of a yellow couch with a black kettlebell and a yellow rubber duck standing on its right side and a black cylinder at its left end; a grey ball has come out from the left and is rolling slowly near the middle of the table.",
}

R = Path("/path/to/project")
O = R / "runs/r31/pred"


def main():
    mode = sys.argv[1]
    k, m = map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    sys.path.insert(0, str(R / "scripts"))
    import r31_predict as P
    items = [(n, f) for i, (n, f) in enumerate(P.h_items()) if i % m == k]
    step = f"{mode}_H" if m == 1 else f"{mode}_H.s{k}"
    _, done = P.cache(f"{mode}_H")
    items = [x for x in items if x[0] not in done]
    if mode == "T3":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        path = next((P.HUB / "models--openai--gpt-oss-120b/snapshots").iterdir())
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype="auto", device_map="cuda").eval()

        def ask(n, f):
            text = P.Q.format(n=6, span="the first 0.5 seconds", scene=ORACLE[n[2:6]]).replace(
                "You see 6 frames, in time order, from the first 0.5 seconds of a video filmed by a fixed camera. ",
                "Here is a description of the last 0.5 seconds of a video filmed by a fixed camera. ")
            msgs = [{"role": "user", "content": text}]
            inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                          reasoning_effort="medium").to("cuda")
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=3000, do_sample=False)
            t = tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)
            t = t.split("<|channel|>final<|message|>")[-1]
            return t.replace("<|return|>", "").replace("<|end|>", "").strip()
        P.run(step, items, ask)
        return
    vlm = P.VLM("qwen35")
    H = {n: P.read(f, (640, 360)) for n, f in items} if mode == "T1" else {}
    q = lambda n: P.Q.format(n=6, span="the first 0.5 seconds", scene=ORACLE[n[2:6]])  # noqa: E731
    if mode == "T1":
        P.run(step, items, lambda n, f: vlm.ask([P.im(H[n][P.win_idx(j)]) for j in P.KS6], q(n)))
    else:  # T2: same prompt, no frames
        P.run(step, items, lambda n, f: vlm.ask([], q(n).replace(
            "You see 6 frames, in time order, from the first 0.5 seconds of a video filmed by a fixed camera. ",
            "Here is a description of the last 0.5 seconds of a video filmed by a fixed camera. ")))


if __name__ == "__main__":
    main()
