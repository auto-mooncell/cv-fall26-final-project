"""Round 69 set R items (written before any edit or generation): removal edits on real fixed-camera clips never used in
an earlier removal round (windows: scripts/r69_rm_frames.py -> runs/r69/rm/src/<clipkey>). Sources: Physics-IQ (centre
view, take 1), IRIS Hitting_cones, Morpheus collision_*, PisaBench real.
side hit: the resting object the mover hits (or whose absence changes what happens next); O is my expected outcome.
side null: an object nothing touches; O is the original event, nothing else changes.
box: [x0, y0, x1, y1] on window frame 11 (960x544), set on the coordinate-grid view of frame 11.
khit: window frame of the hit (hit items) or of the mover's landing (null items) in the original, estimated from the
strips; it is only used for review sheets and checks. Item ids: <clipkey>rm (hit), <clipkey>null (null).
-> runs/r69/rm/items.json. Usage: python3 r69_rm_items.py"""
import json
from pathlib import Path

R = Path("/path/to/project")

TURF = "the green artificial turf"
TABLE = "the bare wooden table"
TABLE_W = "the wooden table and the grey wall behind"
IRIS = "the carpet floor and the white wall behind"
GROOVE = "the empty groove of the ruler track"
STEP = "the grey stone step"
FLOOR = "the light stone floor"


def it(side, src, box, mover, obj, behind, where, O, khit):
    return {"kind": "remove", "side": side, "src": f"runs/r69/rm/src/{src}", "box": box, "mover": mover, "obj": obj,
            "qwen": f"Remove {obj} inside the red rectangle and show {behind} there.",
            "words": f"removed {obj} {where}", "O": O, "khit": khit}


def iris(src, box, kick, khit):
    pre = ("The person kicks the orange ball, which rolls" if kick else "The orange ball keeps rolling")
    return it("hit", src, box, "orange soccer ball", "the pyramid of stacked red and blue cones", IRIS,
              "standing on the floor by the wall",
              f"{pre} across the carpet toward the wall, through the empty spot where the cones stood, and rolls on to "
              "the right; nothing is knocked over or scattered.", khit)


BIG_SMALL = ("The big steel ball keeps rolling to the right along the groove at a steady pace, through the spot where the "
             "small ball was; nothing is hit and no second ball moves.")
EQUAL = ("The rolling steel ball does not stop: it keeps rolling to the right along the groove, through the spot where "
         "the other ball was, and on toward the right side.")
SMALL_BIG = ("The small steel ball keeps rolling to the right along the groove, through the spot where the big ball was, "
             "and on toward the right side; it does not bounce back to the left.")

D = {
 # ---------------- Physics-IQ (30 fps) ----------------
 "Q029rm": it("hit", "Q029", [592, 168, 652, 240], "grey ball", "the orange ball", "the light wooden table",
              "resting against the brown ball in the middle of the table",
              "The grey ball rolls into the brown ball; with nothing in front of it, the brown ball rolls on to the right "
              "across the table while the grey ball slows down behind it.", 22),
 "Q047rm": it("hit", "Q047", [365, 195, 665, 544], "white domino", "the blue mug of red juice", TABLE,
              "under the domino held by the blue clamp",
              "The white domino is released from the blue clamp and falls straight down onto the bare wooden table, where "
              "it bounces and lies flat; there is no splash.", 24),
 "Q050rm": it("hit", "Q050", [580, 185, 735, 268], "rotating stick", "the three standing dominoes on the right", TABLE,
              "next to the stick on the black turntable",
              "The stick on the black turntable swings through the empty spot where the three dominoes stood and hits "
              "nothing; the four dominoes on the left stay standing and nothing falls.", 20),
 "Q050null": it("null", "Q050", [200, 188, 248, 268], "rotating stick", "the leftmost black domino", TABLE,
                "at the far left of the row",
                "The stick swings into the three dominoes on the right and knocks them flat onto the table, as in the "
                "original; nothing else changes.", 20),
 "Q059rm": it("hit", "Q059", [372, 300, 584, 520], "yellow rubber duck", "the open dark green box", TABLE_W,
              "on the table under the duck",
              "The yellow rubber duck is released, falls onto the bare wooden table where the box stood, bounces and comes "
              "to rest lying on the table in plain view.", 23),
 "Q188rm": it("hit", "Q188", [505, 245, 695, 400], "black kettlebell", "the yellow mug", TABLE_W,
              "under the kettlebell",
              "The black kettlebell keeps coming down past where the mug was and settles directly on the wooden table, "
              "where it stays.", 18),
 "Q191rm": it("hit", "Q191", [450, 265, 618, 398], "black kettlebell", "the upside-down white paper cup", TABLE_W,
              "under the kettlebell",
              "The black kettlebell comes down onto the bare wooden table where the cup was and rests there; nothing is "
              "crushed.", 18),
 # ---------------- IRIS Hitting_cones (60 fps) ----------------
 "IF3rm": iris("IF3", [640, 145, 805, 335], True, 20),
 "IF7rm": iris("IF7", [640, 145, 805, 338], True, 20),
 "IF9rm": iris("IF9", [640, 145, 810, 340], True, 20),
 "IM3rm": iris("IM3", [598, 133, 772, 345], False, 25),
 "IM6rm": iris("IM6", [598, 133, 772, 347], False, 30),
 "IS4rm": iris("IS4", [670, 208, 876, 447], False, 38),
 "IS7rm": iris("IS7", [668, 208, 870, 448], True, 38),
 "IS9rm": iris("IS9", [602, 213, 796, 440], False, 30),
 # ---------------- Morpheus collision (30 fps) ----------------
 "MB0rm": it("hit", "MB0", [430, 245, 483, 303], "big steel ball", "the small steel ball", GROOVE,
             "resting in the groove ahead of the big ball", BIG_SMALL, 22),
 "MB3rm": it("hit", "MB3", [356, 203, 407, 258], "big steel ball", "the small steel ball", GROOVE,
             "resting in the groove ahead of the big ball", BIG_SMALL, 21),
 "MB4rm": it("hit", "MB4", [376, 208, 424, 262], "big steel ball", "the small steel ball", GROOVE,
             "resting in the groove ahead of the big ball", BIG_SMALL, 22),
 "ME0rm": it("hit", "ME0", [404, 252, 474, 335], "steel ball", "the resting steel ball on the right", GROOVE,
             "in the groove ahead of the rolling ball", EQUAL, 25),
 "ME2rm": it("hit", "ME2", [410, 195, 475, 270], "steel ball", "the resting steel ball on the right", GROOVE,
             "in the groove ahead of the rolling ball", EQUAL, 25),
 "MS1rm": it("hit", "MS1", [313, 230, 374, 308], "small steel ball", "the big steel ball", GROOVE,
             "resting in the groove ahead of the small ball", SMALL_BIG, 25),
 "MS2rm": it("hit", "MS2", [452, 238, 528, 318], "small steel ball", "the big steel ball", GROOVE,
             "resting in the groove ahead of the small ball", SMALL_BIG, 20),
 "MS3rm": it("hit", "MS3", [424, 310, 488, 390], "small steel ball", "the big steel ball", GROOVE,
             "resting in the groove ahead of the small ball", SMALL_BIG, 22),
 # ---------------- PisaBench real (30 fps) ----------------
 "P005null": it("null", "P005", [632, 140, 705, 360], "grey eraser", "the black cylindrical speaker",
                "the white table top and the beige wall behind", "standing at the right of the table",
                "The grey eraser falls onto the pile of books and boxes at the left of the table and stays on it, as in "
                "the original; nothing else changes.", 20),
 "P013rm": it("hit", "P013", [540, 148, 795, 362], "black bottle", "the two standing books", TURF, "at the right",
              "The black bottle falls onto the grass where the two books stood and lies there; the white bottle with the "
              "yellow cap, the pink box beside it and the water bottle stay standing.", 24),
 "P013null": it("null", "P013", [68, 255, 212, 476], "black bottle", "the white rack", TURF, "at the left",
                "The black bottle falls onto the two standing books at the right and knocks them over flat onto the "
                "grass, as in the original; nothing else changes.", 24),
 "P015null": it("null", "P015", [60, 293, 175, 380], "white box", "the light-blue round box", TURF, "at the far left",
                "The white box drops onto the pile with the red cup and the books in the middle and stays lying there, "
                "as in the original; nothing else changes.", 16),
 "P018null": it("null", "P018", [78, 262, 236, 480], "black bottle", "the white rack", TURF, "at the left",
                "The black bottle drops onto the standing books at the right, slides down in front of them and rolls "
                "onto the grass, as in the original; nothing else changes.", 13),
 "P019null": it("null", "P019", [225, 203, 395, 360], "white box", "the white rack", TURF, "left of the pile",
                "The white box drops onto the pile with the red cup and the books in the middle and comes to rest there, "
                "as in the original; nothing else changes.", 20),
 "P022rm": it("hit", "P022", [598, 118, 845, 360], "black bottle", "the two standing books", TURF, "at the right",
              "The black bottle falls onto the grass where the two books stood and lies there; the water bottle and the "
              "white bottle with the yellow cap stay standing.", 18),
 "P022null": it("null", "P022", [65, 265, 220, 492], "black bottle", "the white rack", TURF, "at the left",
                "The black bottle falls onto the two standing books at the right and knocks them over flat onto the "
                "grass, as in the original; nothing else changes.", 18),
 "P026rm": it("hit", "P026", [352, 376, 480, 490], "white milk carton", "the green tissue box", FLOOR,
              "in front of the left sneaker",
              "The white milk carton falls onto the floor where the green box was, in front of the left sneaker, and "
              "lies there; the blue bottle and the sneakers stay where they are.", 23),
 "P026null": it("null", "P026", [515, 240, 728, 380], "white milk carton", "the black sneaker on the right", FLOOR,
                "on the right",
                "The white milk carton falls onto the green box in front of the left sneaker and comes to rest there, as "
                "in the original; nothing else changes.", 23),
 "P052null": it("null", "P052", [605, 352, 762, 448], "black box", "the white box lying on the floor at the right",
                FLOOR, "below the plush doll",
                "The black box falls onto the floor just behind the pink box and lies there, as in the original; nothing "
                "else changes.", 25),
 "P055null": it("null", "P055", [575, 300, 722, 392], "red wrapped package", "the white box lying on the floor",
                FLOOR, "below the plush doll",
                "The red wrapped package falls onto the floor beside the pink box and the plush doll and stays there, as "
                "in the original; nothing else changes.", 25),
 "P058null": it("null", "P058", [645, 316, 782, 405], "toothpaste tube", "the white box lying on the floor at the right",
                FLOOR, "below the plush doll",
                "The toothpaste tube falls onto the floor next to the green box and lies there, as in the original; "
                "nothing else changes.", 22),
 "P059null": it("null", "P059", [592, 308, 740, 395], "green and white box", "the white box lying on the floor", FLOOR,
                "at the right",
                "The green and white box falls flat onto the floor in the middle and stays there, as in the original; "
                "nothing else changes.", 25),
 "P060null": it("null", "P060", [263, 272, 402, 448], "pink and white box", "the green box", FLOOR, "at the left",
                "The pink and white box falls onto the floor beside the plush doll and the white box and stays there, as "
                "in the original; nothing else changes.", 25),
 "P061null": it("null", "P061", [232, 300, 348, 476], "pink cup", "the green box", FLOOR, "at the left",
                "The pink cup falls onto the floor in the middle, near the red can, bounces and lies there, as in the "
                "original; nothing else changes.", 22),
 "P063null": it("null", "P063", [635, 315, 780, 400], "brown bottle", "the white box lying on the floor", FLOOR,
                "at the right",
                "The brown bottle falls onto the floor next to the green box, bounces and rolls a little to the left, as "
                "in the original; nothing else changes.", 30),
 "P066null": it("null", "P066", [680, 316, 822, 412], "brown bottle", "the white box lying on the floor", FLOOR,
                "at the right",
                "The brown bottle falls onto the floor in the middle, bounces and rolls to the left past the green box, "
                "as in the original; nothing else changes.", 25),
 "P094rm": it("hit", "P094", [336, 180, 482, 383], "orange cup", "the standing green box", STEP, "on the middle step",
              "The orange cup falls straight down onto the stone step where the green box stood, bounces and comes to "
              "rest on that step; nothing else moves.", 16),
 "P094null": it("null", "P094", [758, 38, 942, 208], "orange cup", "the white sneaker on the upper step", STEP,
                "at the top right",
                "The orange cup lands on top of the green box, slides off to the right and comes to rest on the step "
                "beside it, as in the original; nothing else changes.", 16),
 "P095null": it("null", "P095", [752, 200, 928, 356], "black bottle", "the white sneaker on the upper step", STEP,
                "at the right",
                "The black bottle drops onto the orange cup on top of the green box and stays standing on it, as in the "
                "original; nothing else changes.", 14),
 "P098rm": it("hit", "P098", [538, 180, 628, 372], "white box", "the pink cup on its white stand", STEP,
              "on the step under the falling box",
              "The white box falls onto the step where the pink cup on its stand was and lies there; the yellow book, "
              "the green box and the black tumbler stay standing.", 17),
 "P098null": it("null", "P098", [765, 92, 942, 232], "white box", "the white sneaker on the upper step", STEP,
                "at the top right",
                "The white box falls onto the pink cup on its white stand and knocks them over onto the step, as in the "
                "original; nothing else changes.", 17),
 "P099rm": it("hit", "P099", [425, 92, 495, 252], "black box", "the brown bottle", STEP, "on the upper step",
              "The black box falls onto the upper step where the brown bottle stood and lies there; the black tumbler "
              "and the cup noodle beside it stay where they are.", 19),
 "P099null": it("null", "P099", [5, 345, 300, 505], "black box", "the yellow book", STEP, "on the lower step",
                "The black box falls onto the brown bottle on the upper step and knocks it over, as in the original; "
                "nothing else changes.", 19),
 "P101null": it("null", "P101", [5, 352, 300, 508], "black box", "the yellow book", STEP, "on the lower step",
                "The black box falls past the jar with the pink cup on the upper step and ends standing on its end beside "
                "the jar, as in the original; nothing else changes.", 20),
 "P114rm": it("hit", "P114", [312, 249, 432, 436], "white box", "the standing green box", STEP, "on the middle step",
              "The white box falls onto the step where the green box stood and lies there; the brown bottle and the "
              "black tube on the step stay where they are.", 24),
 "P114null": it("null", "P114", [790, 307, 928, 469], "white box", "the white sneaker on the lower step", STEP,
                "at the right",
                "The white box lands on the standing green box and knocks it over onto the step, as in the original; "
                "nothing else changes.", 24),
 "P142rm": it("hit", "P142", [488, 247, 596, 515], "white box", "the standing yellow book", TURF, "in the middle",
              "The white box drops into the gap where the yellow book stood, lands on the grass and knocks the brown "
              "book on the right over flat; the thin white book on the left stays standing.", 19),
 "P144rm": it("hit", "P144", [377, 260, 437, 506], "white box", "the thin white book standing at the left", TURF,
              "at the left of the row",
              "The white box falls onto the grass where the thin white book stood, tips over and lies there; the green "
              "book, the small white book and the brown book stay standing.", 20),
 "P145rm": it("hit", "P145", [505, 195, 615, 425], "white box", "the standing brown book", TURF, "at the right",
              "The white box falls onto the grass where the brown book stood and lies there; the black cup with the "
              "pink card and the two thin white books stay standing.", 20),
 "P145null": it("null", "P145", [665, 425, 928, 544], "white box", "the yellow book lying flat", TURF,
                "at the bottom right",
                "The white box falls onto the brown book at the right, which tips over to the right and lies flat on "
                "the grass, as in the original; nothing else changes.", 20),
 "P146null": it("null", "P146", [125, 330, 236, 400], "black tumbler", "the small white box", TURF, "at the left",
                "The black tumbler falls onto the small white stool with the books, knocks it over and rolls off to "
                "the right onto the grass, as in the original; nothing else changes.", 16),
 "P153null": it("null", "P153", [205, 298, 425, 400], "wooden stick", "the grey pencil case", "the light wooden desk",
                "at the left of the desk",
                "The wooden stick falls onto the desk among the tape roll, the purple box and the black case, as in the "
                "original; nothing else changes.", 20),
 "P159rm": it("hit", "P159", [306, 265, 597, 544], "black tumbler", "the grey neck pillow", TURF, "under the tumbler",
              "The black tumbler falls onto the grass where the neck pillow was, tips over and lies there on the grass "
              "next to the small white box.", 17),
 "P171rm": it("hit", "P171", [412, 364, 540, 512], "black tumbler", "the orange cup noodle", TURF,
              "under the tumbler",
              "The black tumbler falls onto the grass where the cup noodle stood, tips over and lies on the grass next "
              "to the white boxes; the green box on the left stays where it is.", 18),
 "P171null": it("null", "P171", [170, 416, 368, 524], "black tumbler", "the green box lying flat", TURF, "at the left",
                "The black tumbler falls onto the orange cup noodle, knocks it over onto its side and tips over to the "
                "right, as in the original; nothing else changes.", 18),
 "P173rm": it("hit", "P173", [323, 258, 528, 432], "black stick",
              "the stack of a cup noodle with a white box and a book on top", TURF, "under the falling stick",
              "The black stick falls onto the grass where the stack stood and lies there; the white boxes at the front "
              "and on the right stay where they are.", 20),
 "P174rm": it("hit", "P174", [485, 312, 584, 480], "black stick", "the white box standing upright", TURF,
              "next to the cup noodle",
              "The black stick falls onto the grass where the upright white box stood, in front of the cup noodle, and "
              "lies there; the cup noodle and the other white boxes stay where they are.", 18),
 "P183rm": it("hit", "P183", [398, 318, 512, 485], "black tumbler", "the blue tube pack", TURF, "standing in the middle",
              "The black tumbler falls onto the grass where the blue tube pack stood, tips over and lies there; the cup "
              "noodle and the boxes on the left stay where they are.", 18),
 "P278rm": it("hit", "P278", [499, 94, 628, 152], "grey bottle", "the red can lying on top of the orange cone",
              "the top of the orange cone and the fence behind", "on top of the cone",
              "The grey bottle falls past the right side of the cone onto the grass next to the black shoe; nothing is "
              "knocked off the cone, and the cone stays standing.", 24),
}
json.dump(D, open(R / "runs/r69/rm/items.json", "w"), indent=1)
n = {s: sum(v["side"] == s for v in D.values()) for s in ("hit", "null")}
print(len(D), n)
