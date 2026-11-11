"""Round 53 items: 4 removals on 2 fixed-camera Physics-IQ windows (runs/r53/src/{Q35,Q56}); P141rm is reused from round 49
(runs/r49) and is not listed here. Boxes are in frame-11 coordinates (960x544), set on runs/r53/grid_<win>.jpg before any
edit. rm_boxes: one box per removed object, for the SAM 2 tracks the removal baselines need; key_box: the static region the chain sweeps in the source past the edit (VOID's affected region, round-51 D4 style). O: the expected outcome in the
pre-registration (gap vs domino height on frame 11). -> runs/r53/items.json. Usage: python3 r53_items.py"""
import json
from pathlib import Path

R = Path("/path/to/project")
CAM = "A fixed camera films a light wooden table in front of a white wall. "
TT = "on the right is a black turntable with a wooden stick that rotates toward {who}."
items = {
    "Q35rm": {"kind": "remove", "key_box": [0, 180, 350, 470], "side": "hit", "src": "runs/r53/src/Q35", "box": [358, 186, 611, 434],
              "rm_boxes": [[372, 196, 424, 424], [465, 196, 512, 428], [547, 196, 597, 428]], "mover": "purple domino",
              "qwen": "Remove the pink, green and blue dominoes inside the red rectangle and show the empty wooden table and the white wall there.",
              "state": CAM + "Three coloured wooden dominoes stand upright on the table: yellow and red at the left, and "
                       "purple on the far right, with a wide empty space between the red and the purple domino; "
                       + TT.format(who="the purple domino"),
              "words": "removed the pink, green and blue dominoes from the middle of the row",
              "O": "The stick pushes the purple domino, which falls to the left into the empty space and lies flat on the table; the red and yellow dominoes stay standing and do not move."},
    "Q35null": {"kind": "remove", "key_box": [0, 180, 615, 470], "side": "null", "src": "runs/r53/src/Q35", "box": [455, 186, 524, 434],
                "rm_boxes": [[465, 196, 512, 428]], "mover": "purple domino",
                "qwen": "Remove the green domino inside the red rectangle and show the empty wooden table and the white wall there.",
                "state": CAM + "Five coloured wooden dominoes stand upright in a row: yellow, red and pink at the left, then a "
                         "short empty space, then blue and purple; " + TT.format(who="the purple domino"),
                "words": "removed the green domino from the middle of the row",
                "O": "The stick pushes the purple domino, which knocks over the blue one; the blue domino falls across the short gap onto the pink one, and pink, red and yellow topple one after another to the left, as in the original."},
    "Q56rm": {"kind": "remove", "key_box": [540, 222, 648, 362], "side": "hit", "src": "runs/r53/src/Q56", "box": [645, 226, 750, 357],
              "rm_boxes": [[652, 232, 689, 350], [700, 232, 744, 350]], "mover": "rightmost black domino",
              "qwen": "Remove the black and the white domino inside the red rectangle and show the empty wooden table and the white wall there.",
              "state": CAM + "A yellow rubber duck sits in the middle of the table. Left of the duck four black and white "
                       "dominoes stand upright in a row. Right of the duck stand one white domino and, after an empty "
                       "space, one black domino; " + TT.format(who="the black domino"),
              "words": "removed the two middle dominoes of the group right of the duck",
              "O": "The stick pushes the rightmost black domino, which falls to the left into the empty space and lies flat; the white domino next to the duck, the duck and the four dominoes left of the duck stay standing and do not move."},
    "Q56null": {"kind": "remove", "key_box": [540, 222, 808, 362], "side": "null", "src": "runs/r53/src/Q56", "box": [386, 170, 592, 394],
                "rm_boxes": [[393, 174, 584, 388]], "mover": "rightmost black domino",
                "qwen": "Remove the yellow rubber duck inside the red rectangle and show the empty wooden table and the white wall there. Keep every domino exactly as it is.",
                "state": CAM + "Two groups of four black and white dominoes stand upright in one row with a wide empty "
                         "space between the groups; " + TT.format(who="the rightmost domino"),
                "words": "removed the yellow rubber duck between the two groups of dominoes",
                "O": "The stick pushes the rightmost domino and the four dominoes of the right group topple to the left one after another; the last one falls into the wide empty space and lies flat; the four dominoes of the left group stay standing and do not move."},
}
json.dump(items, open(R / "runs/r53/items.json", "w"), indent=1)
for k, v in items.items():
    print(k, v["side"], v["box"], "|", v["state"][:150])
