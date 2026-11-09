"""Round 49 source windows (no GPU): the round-44 window code (r44_frames.window / main) on new clips never used before,
-> runs/r49/src/<item>/{src.mp4, meta.json}, runs/r49/grid11_<k>.jpg, runs/r49/win_strips.jpg.
Usage (venv cosmos25): python -I r49_frames.py [ITEM ...]"""
import sys
from pathlib import Path

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r44_frames as F  # noqa: E402

# item: (clip id, e = source frame at pinned frame 11, crop (x0, y0, w))
ITEMS = {
 "P40": ("pisa/0040", 30, (0, 270, 1080)),
 "P141": ("pisa/0141", 8, (0, 270, 1080)),
 "P130": ("pisa/0130", 20, (0, 270, 1080)),
 "IB2": ("iris/Falling_ball/big/02", 40, (0, 0, 3840)),
 "IB5": ("iris/Falling_ball/big/05", 40, (0, 0, 3840)),
 "IM4": ("iris/Falling_ball/mid/04", 60, (0, 0, 3840)),
 "MC0": ("morph/rolling_empty_can/video_0", 20, (0, 300, 1280)),
 "MC2": ("morph/rolling_empty_can/video_2", 20, (0, 300, 1280)),
}
F.O = R / "runs/r49"
F.ITEMS = ITEMS
F.KS = (0, 11, 20, 28, 36, 44, 52, 60, 72, 84, 95)
F.main()
