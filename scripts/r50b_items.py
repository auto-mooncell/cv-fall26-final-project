"""Round 50b items: 9 edits on 3 real handheld WISA-80K windows (runs/r50b/src/{C6,T3,D4}), the round-49 structure
(4 removals: 2 hit + 2 null; 5 inserts: 3 on-path + 2 off-path). Boxes are in frame-11 coordinates (960x544), set on
runs/r50b/grid_<win>.jpg before any edit. Null and off-path items: O is the original video. Hit and on-path items: O is
my expected outcome, as in rounds 49-50a. -> runs/r50b/items.json. Usage: python3 r50b_items.py"""
import json
from pathlib import Path

R = Path("/path/to/project")
CAM = "A handheld camera, moving slowly to follow the action, films "
C6 = ("brown cardboard steps going down to the right in a garden, with grass, a hedge and a fallen yellow pot behind{pan}"
      "; {extra}a small glass ball is at the top edge of the highest step and is starting to roll down.")
T3 = ("a curving grey toy race track with white rails on a sandy floor, with small green toy trees, a grandstand of toy "
      "spectators and chocolate figures in the background{tun}; {extra}a green egg and a pink egg are rolling down the far "
      "end of the track toward the camera.")
D4 = ("a long line of small red and white dominoes standing on a wooden board on gravel, with giant red blocks behind; "
      "on the left a pile of yellow and grey pieces lies where a tower collapsed, {extra}and the dominoes are toppling one "
      "after another from left to right.")
PAN, TUN = " and a metal pan at the bottom right", " and a blue tunnel at the bottom right where the track ends"
ADD = ("Add one small solid wooden block {where} inside the red rectangle. It fits inside the rectangle, rests on the "
       "{surf} with a soft contact shadow and is lit like the {surf}. Do not move, remove or change any other object.")
items = {
    "T3rm": {"kind": "remove", "side": "hit", "src": "runs/r50b/src/T3", "box": [805, 405, 960, 544], "mover": "green egg",
             "qwen": "Remove the blue tunnel inside the red rectangle and show the grey track with white rails continuing and the sandy floor there.",
             "state": CAM + T3.format(tun=" and the track running on to the bottom right", extra=""),
             "words": "removed the blue tunnel at the end of the track",
             "O": "The eggs roll down the curving track toward the camera as in the original, and roll on along the track at the bottom right where the tunnel was, instead of disappearing into a tunnel."},
    "D4rm": {"kind": "remove", "side": "hit", "src": "runs/r50b/src/D4", "box": [630, 300, 740, 352], "mover": "toppling dominoes",
             "qwen": "Remove the standing small dominoes inside the red rectangle and show the empty wooden board there.",
             "state": CAM + D4.format(extra="a short stretch of the line ahead of the toppling dominoes is empty, leaving a gap, "),
             "words": "removed a short stretch of standing dominoes ahead of the chain",
             "O": "The dominoes keep toppling to the right up to the gap; the last domino before the gap falls into the empty space and the chain stops there; the dominoes after the gap stay standing."},
    "C6null": {"kind": "remove", "side": "null", "src": "runs/r50b/src/C6", "box": [785, 380, 960, 520], "mover": "glass ball",
               "qwen": "Remove the metal pan inside the red rectangle and show the brown cardboard steps and the grass there.",
               "state": CAM + C6.format(pan="", extra=""),
               "words": "removed the metal pan at the bottom right",
               "O": "The glass ball rolls slowly down the steps from one step to the next, as in the original; nothing else moves."},
    "T3null": {"kind": "remove", "side": "null", "src": "runs/r50b/src/T3", "box": [118, 246, 182, 330], "mover": "green egg",
               "qwen": "Remove the small green toy tree inside the red rectangle and show the sandy floor and the wall behind there.",
               "state": CAM + T3.format(tun=TUN, extra=""),
               "words": "removed a small toy tree at the left",
               "O": "The eggs roll down the curving track toward the camera and toward the blue tunnel, as in the original; nothing else moves."},
    "C6on": {"kind": "insert", "side": "on", "type": "block", "src": "runs/r50b/src/C6", "box": [330, 215, 410, 280],
             "mover": "glass ball", "kstar": 29,
             "qwen": ADD.format(where="on the brown cardboard step", surf="step"),
             "state": CAM + C6.format(pan=PAN, extra="a small solid wooden block stands on the second step, and "),
             "words": "added a small wooden block on the step below the ball",
             "O": "The glass ball drops from the top step onto the next step, rolls into the small wooden block and stops against it or bounces back a little; the block stays in place."},
    "T3on": {"kind": "insert", "side": "on", "type": "block", "src": "runs/r50b/src/T3", "box": [420, 340, 500, 395],
             "mover": "green egg", "kstar": 47,
             "qwen": ADD.format(where="on the grey track between its white rails", surf="track"),
             "state": CAM + T3.format(tun=TUN, extra="a small solid wooden block stands on the track in the near bend, and "),
             "words": "added a small wooden block on the track in the near bend",
             "O": "The eggs roll down the track into the wooden block; the first egg hits the block and stops against it or bounces back, and the egg behind it bunches up; the block stays in place."},
    "D4on": {"kind": "insert", "side": "on", "type": "block", "src": "runs/r50b/src/D4", "box": [665, 280, 725, 345],
             "mover": "toppling dominoes", "kstar": 35,
             "qwen": ADD.format(where="standing on the wooden board in the line of dominoes", surf="board"),
             "state": CAM + D4.format(extra="a small solid wooden block stands in the line ahead of the toppling dominoes, "),
             "words": "added a small wooden block in the line of dominoes ahead of the chain",
             "O": "The dominoes topple to the right up to the wooden block; the last one falls against the block and stops; the block does not move and the dominoes after the block stay standing."},
    "C6off": {"kind": "insert", "side": "off", "type": "block", "src": "runs/r50b/src/C6", "box": [600, 240, 680, 292],
              "mover": "glass ball", "kstar": 40,
              "qwen": ADD.format(where="on the grass", surf="grass"),
              "state": CAM + C6.format(pan=PAN, extra="a small wooden block lies on the grass behind the steps, and "),
              "words": "added a small wooden block on the grass behind the steps",
              "O": "The glass ball rolls slowly down the steps from one step to the next, as in the original; it never reaches the wooden block on the grass, which does not move."},
    "T3off": {"kind": "insert", "side": "off", "type": "block", "src": "runs/r50b/src/T3", "box": [150, 420, 260, 480],
              "mover": "green egg", "kstar": 53,
              "qwen": ADD.format(where="on the sandy floor", surf="floor"),
              "state": CAM + T3.format(tun=TUN, extra="a small wooden block lies on the sand at the left, and "),
              "words": "added a small wooden block on the sand at the left",
              "O": "The eggs roll down the curving track toward the camera, as in the original; they never reach the wooden block on the sand, which does not move."},
}
json.dump(items, open(R / "runs/r50b/items.json", "w"), indent=1)
for k, v in items.items():
    print(k, v["kind"], v["side"], v["box"], "|", v["state"][:170])
