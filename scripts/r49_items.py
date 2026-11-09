"""Round 49 items (written before any edit): the full layer on new fixed-camera clips. kind remove -> PF2 route,
kind insert -> contact module -> PF4 route. side: on / off (inserts), hit / null (removals)."""
import json

KEEP = " Do not move, remove or change any other object."


def ins(what, where, surf):
    return (f"Add {what} {where} inside the red rectangle. It fits inside the rectangle, rests on the {surf} with a soft "
            f"contact shadow and is lit like the {surf}." + KEEP)


def rem(what, show):
    return f"Remove the {what} inside the red rectangle and show {show} there."


IRIS = ("A fixed camera films a white wall above a brown wooden floor, with a metal pipe on the left and a person in brown "
        "trousers standing on the right; {act}{obj}.")
CAN = ("A fixed camera films a light wooden ramp sloping down to the right in front of a grey wall{obj}; an empty red soda "
       "can is lying on its side at the top left of the ramp and is starting to roll slowly down it.")
P141 = ("A fixed camera films green artificial turf with a black cup with a white card on it, a thin white book standing "
        "upright, a green book standing upright{brown}{yellow}; a white box is falling from above at the right.")
P130 = ("A fixed camera films a grey carpet in front of a grey sofa, with a black thermos, a white case, a roll of grey tape "
        "and a small white cup on the carpet{box}; a person on the right has just thrown a long wooden plank, which is "
        "flying through the air toward the middle of the scene.")
P40 = ("A fixed camera films a wooden floor in front of a white door, with a horizontal paper towel roll lying on top of "
       "a white box and an orange box standing upright, a red cola can standing on top of the roll and a row of blue "
       "packs behind{milk}; silver cans are falling from above onto the paper towel roll.")

D = {
 "P141rm": dict(kind="remove", side="hit", src="P141", box=[688, 205, 795, 430], mover="white box",
                qwen=rem("brown book standing upright", "the green artificial turf"),
                state=P141.format(brown="", yellow=" and a yellow book lying flat at the bottom right"),
                words="removed the brown book standing upright at the right",
                O="The white box falls onto the grass at the right, where the brown book was, and lies there; the green "
                  "book, the thin white book and the black cup with the card stay standing and do not move."),
 "P141null": dict(kind="remove", side="null", src="P141", box=[855, 455, 960, 544], mover="white box",
                  qwen=rem("yellow book lying flat", "the green artificial turf"),
                  state=P141.format(brown=" and a brown book standing upright at the right", yellow=""),
                  words="removed the yellow book lying flat at the bottom right corner",
                  O="The white box falls onto the brown book, which falls to the left onto the green book; the books "
                    "topple one after another to the left like dominoes, as far as the black cup with the card."),
 "P130rm": dict(kind="remove", side="hit", src="P130", box=[438, 185, 708, 388], mover="wooden plank",
                qwen=rem("cardboard box", "the grey carpet and the sofa behind"),
                state=P130.format(box=""), words="removed the open cardboard box in the middle",
                O="The wooden plank falls straight down onto the carpet where the cardboard box was, just behind the small "
                  "objects, and stays there; it does not slide off to the right, and the small objects hardly move."),
 "P40null": dict(kind="remove", side="null", src="P40", box=[770, 300, 950, 544], mover="silver cans",
                 qwen=rem("milk carton", "the wooden floor and the blue packs behind"),
                 state=P40.format(milk=""), words="removed the milk carton at the front right",
                 O="The falling cans hit the paper towel roll; the roll, the cola can and both boxes tumble down onto the "
                   "floor and the cans scatter on the floor, as in the original."),
 "IB2on": dict(kind="insert", side="on", type="box", src="IB2", box=[400, 360, 570, 480], mover="grey ball",
               qwen=ins("one closed brown cardboard box", "on the wooden floor", "floor"),
               state=IRIS.format(act="the person is holding a large shiny grey ball at waist height and is about to drop "
                                     "it", obj=", and a closed brown cardboard box stands on the floor below it"),
               words="added a closed cardboard box on the floor", kstar=32,
               O="The grey ball drops onto the top of the cardboard box, bounces up off it, then falls off the box onto "
                 "the floor beside it and rolls a little; the box stays in place."),
 "IM4on": dict(kind="insert", side="on", type="block", src="IM4", box=[300, 420, 380, 470], mover="blue ball",
               qwen=ins("one small solid wooden block", "on the floor", "floor"),
               state=IRIS.format(act="a small light-blue ball has just been tossed and is falling through the air",
                                 obj=", and a small wooden block stands on the floor at the left"),
               words="added a small wooden block on the floor", kstar=56,
               O="The blue ball bounces on the floor, moves to the left into the wooden block and bounces back off it "
                 "or stops against it; the block hardly moves."),
 "MC0on": dict(kind="insert", side="on", type="block", src="MC0", box=[380, 200, 440, 275], mover="soda can",
               qwen=ins("one small solid wooden block", "on the sloping wooden ramp", "ramp"),
               state=CAN.format(obj=" and a small wooden block standing on the middle of the ramp"),
               words="added a small wooden block on the ramp", kstar=68,
               O="The can rolls slowly down the ramp into the wooden block and stops against it; the block stays in "
                 "place."),
 "IB5off": dict(kind="insert", side="off", type="box", src="IB5", box=[70, 380, 210, 470], mover="grey ball",
                qwen=ins("one closed brown cardboard box", "on the wooden floor", "floor"),
                state=IRIS.format(act="a large shiny grey ball has just been dropped and is falling through the air",
                                  obj=", and a closed brown cardboard box stands on the floor at the far left"),
                words="added a closed cardboard box on the floor at the far left", kstar=32,
                O="The grey ball falls to the floor in the middle, bounces a few times and rolls slightly to the right, "
                  "as in the original; it never reaches the box, which does not move."),
 "MC2off": dict(kind="insert", side="off", type="mug", src="MC2", box=[150, 420, 240, 500], mover="soda can",
                qwen=ins("one white ceramic mug", "on the grey surface below the ramp", "surface"),
                state=CAN.format(obj=" and a white mug on the grey surface below the ramp"),
                words="added a white mug on the surface below the ramp", kstar=68,
                O="The can rolls slowly down the ramp as in the original; the mug below the ramp stays where it is."),
}
for v in D.values():
    v["src"] = f"runs/r49/src/{v['src']}"
json.dump(D, open("items.json", "w"), indent=1)
print(len(D), {k: v["kind"] + "/" + v["side"] for k, v in D.items()})
