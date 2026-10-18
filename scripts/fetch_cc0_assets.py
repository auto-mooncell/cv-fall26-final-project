"""Fetch a small set of CC0 Poly Haven assets for the TRK-Render set (HDRIs 1k, surface textures 2k).

Poly Haven assets are CC0 (https://polyhaven.com/license). Direct file URLs, no login. Missing names are
skipped and listed. Writes assets/cc0/{hdri,textures}/ and assets/cc0/manifest.json.
"""
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/path/to/project/assets/cc0")
HDRIS = ["brown_photostudio_05", "wooden_lounge", "lythwood_room", "studio_small_08", "artist_workshop",
         "hotel_room", "small_empty_room_1", "photo_studio_loft_hall"]
TEXTURES = ["wood_table", "wood_floor_worn", "stained_pine", "concrete_floor_damaged_01", "laminate_floor_02",
            "wood_planks_grey", "rubber_tiles", "fabric_pattern_07", "dark_wooden_planks", "plywood",
            "marble_01", "brown_leather"]


def get(url, path):
    if path.exists() and path.stat().st_size > 0:
        return True
    try:
        with urlopen(Request(url, headers={"User-Agent": "research-asset-fetch/1.0"}), timeout=60) as r:
            data = r.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return True
    except Exception as e:  # noqa: BLE001
        print("skip", url, e)
        return False


def main():
    man = {"licence": "CC0 1.0 (Poly Haven)", "hdri": [], "textures": []}
    for n in HDRIS:
        if get(f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/{n}_1k.hdr", ROOT / "hdri" / f"{n}_1k.hdr"):
            man["hdri"].append({"name": n, "file": f"hdri/{n}_1k.hdr", "source": f"https://polyhaven.com/a/{n}"})
    for n in TEXTURES:
        ok = get(f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{n}/{n}_diff_2k.jpg", ROOT / "textures" / f"{n}_diff_2k.jpg")
        okr = get(f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{n}/{n}_rough_2k.jpg", ROOT / "textures" / f"{n}_rough_2k.jpg")
        if ok:
            man["textures"].append({"name": n, "diff": f"textures/{n}_diff_2k.jpg", "rough": f"textures/{n}_rough_2k.jpg" if okr else None,
                                    "source": f"https://polyhaven.com/a/{n}"})
    (ROOT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(len(man["hdri"]), "hdris,", len(man["textures"]), "textures")


if __name__ == "__main__":
    main()
