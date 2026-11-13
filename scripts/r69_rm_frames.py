"""Round 69 set R source windows (no GPU): the round-44 window code (r44_frames.window / main) on clips never used in an
earlier removal round -> runs/r69/rm/src/<clipkey>/{src.mp4, meta.json}, runs/r69/rm/grid11_<k>.jpg, win_strips.jpg.
Physics-IQ ids piq/<scenario> (centre view, take 1, CC BY 4.0) are added to r44_survey.clips().
Usage (venv cosmos25): python r69_rm_frames.py [ITEM ...]"""
import sys
from pathlib import Path

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
import r44_frames as F  # noqa: E402

_clips = F.S.clips


def clips():
    out = _clips()
    for p in sorted((R / "data/piq_full/videos").glob("*_perspective-center_take-1_trimmed-*.mp4")):
        out[f"piq/{p.stem.split('trimmed-')[-1]}"] = p
    return out


F.S.clips = clips

FULL4K = (16, 0, 3808)  # 16:9 inside 3840x2160 (h = 2158)
MOR = 640  # Morpheus: 2x zoom band on the ruler groove, h = 363
# item: (clip id, e = source frame at pinned frame 11, crop (x0, y0, w))
ITEMS = {
 # Physics-IQ (30 fps)
 "Q029": ("piq/ball-train", 80, FULL4K),
 "Q047": ("piq/domino-in-juice", 75, FULL4K),
 "Q050": ("piq/dominos-with-space", 78, FULL4K),
 "Q059": ("piq/duck-falls-in-box", 82, FULL4K),
 "Q188": ("piq/weight-on-ceramic", 66, FULL4K),
 "Q191": ("piq/weight-on-paper", 64, FULL4K),
 # IRIS Hitting_cones (60 fps)
 "IF3": ("iris/Hitting_cones/fast/03", 50, FULL4K),
 "IF7": ("iris/Hitting_cones/fast/07", 64, FULL4K),
 "IF9": ("iris/Hitting_cones/fast/09", 52, FULL4K),
 "IM3": ("iris/Hitting_cones/mid/03", 65, FULL4K),
 "IM6": ("iris/Hitting_cones/mid/06", 55, FULL4K),
 "IS4": ("iris/Hitting_cones/slow/04", 60, FULL4K),
 "IS7": ("iris/Hitting_cones/slow/07", 25, FULL4K),
 "IS9": ("iris/Hitting_cones/slow/09", 45, FULL4K),
 # Morpheus collision (30 fps), 1280x1024
 "MB0": ("morph/collision_big_hits_small/video_0", 117, (330, 300, MOR)),
 "MB3": ("morph/collision_big_hits_small/video_3", 32, (200, 300, MOR)),
 "ME0": ("morph/collision_equal/video_0", 139, (330, 300, MOR)),
 "ME2": ("morph/collision_equal/video_2", 187, (300, 300, MOR)),
 "MS2": ("morph/collision_small_hits_big/video_2", 10, (200, 300, MOR)),
 "MB4": ("morph/collision_big_hits_small/video_4", 97, (300, 300, MOR)),
 "MS1": ("morph/collision_small_hits_big/video_1", 72, (330, 300, MOR)),
 "MS3": ("morph/collision_small_hits_big/video_3", 19, (200, 300, MOR)),
 # PisaBench real (30 fps, 1080x1080): horizontal band
 "P005": ("pisa/0005", 20, (0, 200, 1080)),
 "P013": ("pisa/0013", 10, (0, 350, 1080)),
 "P015": ("pisa/0015", 44, (0, 270, 1080)),
 "P018": ("pisa/0018", 12, (0, 350, 1080)),
 "P019": ("pisa/0019", 26, (0, 270, 1080)),
 "P022": ("pisa/0022", 12, (0, 350, 1080)),
 "P026": ("pisa/0026", 23, (0, 320, 1080)),
 "P052": ("pisa/0052", 27, (0, 420, 1080)),
 "P055": ("pisa/0055", 15, (0, 420, 1080)),
 "P058": ("pisa/0058", 15, (0, 420, 1080)),
 "P059": ("pisa/0059", 25, (0, 420, 1080)),
 "P060": ("pisa/0060", 28, (0, 420, 1080)),
 "P061": ("pisa/0061", 48, (0, 420, 1080)),
 "P063": ("pisa/0063", 20, (0, 420, 1080)),
 "P066": ("pisa/0066", 32, (0, 420, 1080)),
 "P094": ("pisa/0094", 26, (0, 200, 1080)),
 "P095": ("pisa/0095", 8, (0, 40, 1080)),
 "P098": ("pisa/0098", 16, (0, 150, 1080)),
 "P099": ("pisa/0099", 21, (0, 150, 1080)),
 "P101": ("pisa/0101", 20, (0, 150, 1080)),
 "P114": ("pisa/0114", 36, (0, 150, 1080)),
 "P142": ("pisa/0142", 17, (0, 270, 1080)),
 "P144": ("pisa/0144", 13, (0, 270, 1080)),
 "P145": ("pisa/0145", 17, (0, 300, 1080)),
 "P146": ("pisa/0146", 14, (0, 200, 1080)),
 "P153": ("pisa/0153", 8, (0, 270, 1080)),
 "P159": ("pisa/0159", 14, (0, 230, 1080)),
 "P171": ("pisa/0171", 11, (0, 290, 1080)),
 "P173": ("pisa/0173", 12, (0, 380, 1080)),
 "P174": ("pisa/0174", 20, (0, 380, 1080)),
 "P183": ("pisa/0183", 8, (0, 300, 1080)),
 "P278": ("pisa/0278", 10, (0, 300, 1080)),
}
F.O = R / "runs/r69/rm"
F.ITEMS = ITEMS
F.KS = (0, 11, 15, 20, 28, 36, 48, 60, 72, 84, 95)
if __name__ == "__main__":
    F.main()
