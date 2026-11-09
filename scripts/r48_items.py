"""Round 48 items: same scenes / paths as rounds 45-47, new inserted object types (ball, topple, soft)."""
import json

TAB = "A fixed camera films a light wooden table in front of a yellow sofa, with "
BN_T = TAB + ("a red ball and a brown ball at the back of the table and {obj}; an orange ball has just been launched from "
              "a black tube on the left and is rolling fast to the right across the table.")
BD_T = TAB + ("a yellow rubber duck on the right of the table and {obj}; a brown ball has just been launched from a black "
              "tube on the left and is rolling fast to the right across the table.")
RF_T = ("A fixed camera films a light wooden table with a white box standing at the back and {obj}; a brown ball has just "
        "been launched from a black tube on the left and is rolling fast to the right across the table.")
RR_T = ("A fixed camera films a wooden floor by a white wall with two black kettlebells and a mirror on the right, and "
        "{obj}; a yellow tennis ball is rolling away from the camera across the floor toward the kettlebells.")
I1_T = ("A fixed camera films a carpeted room with a white wall, a window, a pyramid of red and blue plastic cones and "
        "{obj}; a kicked orange-and-black football is rolling slowly to the right across the carpet.")
I2_T = ("A fixed camera films a carpeted room with a pyramid of red and blue plastic cones by the white wall and {obj}; a "
        "person has just kicked an orange-and-black football, which is rolling to the right across the carpet.")
M1_T = ("A fixed camera films a light wooden ramp sloping down to the right in front of a white wall, with {obj}; an orange "
        "is rolling down the ramp to the right.")
KEEP = " Do not move, remove or change any other object."


def q(what, where, surf):
    return (f"Add {what} {where} inside the red rectangle. It fits inside the rectangle, rests on the {surf} with a soft "
            f"contact shadow and is lit like the {surf}." + KEEP)


SRC = {"BN": "runs/r46/src/BN", "BD": "runs/r46/src/BD", "RF": "runs/r46/src/RF", "RR": "runs/r46/src/RR",
       "I1": "runs/r45/edit/I1on", "I2": "runs/r45/edit/I2front", "M1": "runs/r45/edit/M1on"}
MP4 = {"BN": "runs/r46/src/BN/src.mp4", "BD": "runs/r46/src/BD/src.mp4", "RF": "runs/r46/src/RF/src.mp4",
       "RR": "runs/r46/src/RR/src.mp4", "I1": "runs/r44/src/I1/src.mp4", "I2": "runs/r44/src/I2/src.mp4",
       "M1": "runs/r44/src/M1/src.mp4"}
T = {"BN": BN_T, "BD": BD_T, "RF": RF_T, "RR": RR_T, "I1": I1_T, "I2": I2_T, "M1": M1_T}
MOVER = {"BN": "orange ball", "BD": "brown ball", "RF": "brown ball", "RR": "tennis ball", "I1": "football",
         "I2": "football", "M1": "orange"}
KSTAR = {"BN": 20, "BD": 20, "RF": 20, "RR": 32, "I1": 24, "I2": 24, "M1": 52}
# it: (scene, side, type, box, qwen object, qwen where, surface, state object, words, expected)
D = {
    "BNball": ("BN", "on", "ball", [615, 195, 675, 254], "one green tennis ball lying still", "on the table", "table",
               "a green tennis ball lying still on the table", "added a green tennis ball on the table",
               "The orange ball rolls to the right into the green tennis ball and knocks it away to the right; the orange "
               "ball slows down or stops; the two balls at the back do not move."),
    "RFball": ("RF", "on", "ball", [715, 225, 785, 300], "one small blue rubber ball lying still", "on the table", "table",
               "a small blue rubber ball lying still on the table", "added a small blue rubber ball on the table",
               "The brown ball rolls to the right into the blue ball and knocks it away to the right; the brown ball slows "
               "down or stops; the white box does not move."),
    "RRball": ("RR", "on", "ball", [405, 270, 475, 338], "one small red rubber ball lying still", "on the floor", "floor",
               "a small red rubber ball lying still on the floor", "added a small red rubber ball on the floor",
               "The tennis ball rolls into the red ball and knocks it further away from the camera toward the kettlebells; "
               "the tennis ball slows down or stops."),
    "BDcup": ("BD", "on", "topple", [608, 140, 662, 250], "one empty white paper cup standing upright", "on the table",
              "table", "an empty white paper cup standing upright on the table",
              "added an empty paper cup standing on the table",
              "The brown ball rolls to the right into the paper cup and knocks it over or sends it flying; the ball keeps "
              "rolling to the right, more slowly."),
    "BNcan": ("BN", "on", "topple", [615, 150, 668, 254], "one empty red soda can standing upright", "on the table", "table",
              "an empty red soda can standing upright on the table", "added an empty soda can standing on the table",
              "The orange ball rolls to the right into the empty can and knocks it over or sends it flying; the ball keeps "
              "rolling to the right; the two balls at the back do not move."),
    "I1bottle": ("I1", "on", "topple", [600, 320, 650, 452], "one empty clear plastic water bottle standing upright",
                 "on the carpet", "carpet", "an empty plastic water bottle standing upright on the carpet",
                 "added an empty plastic bottle standing on the carpet",
                 "The football rolls into the empty bottle and knocks it over; the football keeps rolling to the right toward "
                 "the pyramid of cones."),
    "RRpillow": ("RR", "on", "soft", [380, 270, 500, 338], "one soft grey cushion lying flat", "on the floor", "floor",
                 "a soft grey cushion lying on the floor", "added a soft cushion on the floor",
                 "The tennis ball rolls into the soft cushion and stops against it without bouncing back; the cushion hardly "
                 "moves and the ball does not reach the kettlebells."),
    "RFpillow": ("RF", "on", "soft", [690, 230, 810, 300], "one small soft white pillow lying flat", "on the table", "table",
                 "a small soft white pillow lying on the table", "added a small soft pillow on the table",
                 "The brown ball rolls to the right into the soft pillow and stops against it without bouncing back; the "
                 "pillow hardly moves; the white box does not move."),
    "M1towel": ("M1", "on", "soft", [455, 245, 545, 293], "one folded soft white towel lying flat",
                "on the sloping wooden ramp", "ramp", "a folded soft white towel lying on the ramp",
                "added a folded towel on the ramp",
                "The orange rolls down the ramp into the folded towel and stops against it; the towel stays in place."),
    "BNball_off": ("BN", "off", "ball", [615, 145, 670, 198], "one green tennis ball lying still", "on the table", "table",
                   "a green tennis ball lying still on the table", "added a green tennis ball on the table",
                   "The orange ball rolls to the right in front of the green tennis ball without touching it and leaves the "
                   "table on the right; the tennis ball and the two balls at the back do not move."),
    "RRball_off": ("RR", "off", "ball", [600, 270, 680, 340], "one small red rubber ball lying still", "on the floor",
                   "floor", "a small red rubber ball lying still on the floor", "added a small red rubber ball on the floor",
                   "The tennis ball rolls past the red ball without touching it and comes to rest against the left kettlebell "
                   "as in the original; the red ball does not move."),
    "I2bottle_off": ("I2", "off", "topple", [560, 320, 610, 440], "one empty clear plastic water bottle standing upright",
                     "on the carpet", "carpet", "an empty plastic water bottle standing upright on the carpet",
                     "added an empty plastic bottle standing on the carpet",
                     "The football rolls past behind the bottle without touching it, reaches the pyramid of cones and knocks "
                     "cones over; the bottle stays standing."),
    "RFpillow_off": ("RF", "off", "soft", [690, 400, 810, 470], "one small soft white pillow lying flat", "on the table",
                     "table", "a small soft white pillow lying on the table", "added a small soft pillow on the table",
                     "The brown ball rolls to the right behind the pillow, between the pillow and the white box, without "
                     "touching either, and leaves on the right; nothing else moves."),
}
out = {}
for it, (sc, side, ty, box, what, where, surf, sobj, words, exp) in D.items():
    out[it] = {"scene": sc, "src": SRC[sc], "src_mp4": MP4[sc], "side": side, "type": ty, "box": box,
               "kstar": KSTAR[sc], "qwen": q(what, where, surf), "state": T[sc].format(obj=sobj), "words": words,
               "mover": MOVER[sc], "O": exp}
json.dump(out, open("items.json", "w"), indent=1)
print(len(out), "items,", sum(v["side"] == "on" for v in out.values()), "on-path")
