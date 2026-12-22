"""Write one pipeline command per edit of data/edits/*.json (removals and additions with a consequence).

    python -m video_edit.run_edit_list --edits data/edits/removal_fixed.json --videos VIDEO_DIR --out runs/removal_fixed

VIDEO_DIR holds the source clips under the "src" path of each edit (4 s, 96 frames, 24 fps; see the README). The script writes
<out>/<edit>/edit.json for every edit and <out>/commands.sh with the commands to run."""
import argparse
import json
from pathlib import Path


def instruction(item):
    return item.get("qwen") or item["words"][0].upper() + item["words"][1:] + "."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edits", required=True, type=Path)
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--generator-transformer", default="$GENERATOR")
    parser.add_argument("--moving-camera", action="store_true")
    parser.add_argument("--pin", choices=["region", "start"], default="region")
    args = parser.parse_args()
    lines = []
    missing = 0
    for name, item in json.loads(args.edits.read_text(encoding="utf8")).items():
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        clip = args.videos / item["src"] / "src.mp4"
        missing += not clip.exists()
        spec = {"kind": "remove" if item["kind"] == "remove" else "add", "box": item["box"], "instruction": instruction(item),
                "edit_words": item["words"], "mover": item["mover"], "t_e": 11}
        (folder / "edit.json").write_text(json.dumps(spec, indent=1), encoding="utf8")
        options = " --moving-camera" if args.moving_camera else ""
        options += " --pin start" if args.pin == "start" else ""
        lines.append(f"python -m video_edit.pipeline --src {clip.as_posix()} --edit {(folder / 'edit.json').as_posix()} "
                     f"--out {folder.as_posix()} --generator-transformer {args.generator_transformer}{options}")
    (args.out / "commands.sh").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
    print(f"{len(lines)} commands written to {args.out / 'commands.sh'}; {missing} source clips not found")


if __name__ == "__main__":
    main()
