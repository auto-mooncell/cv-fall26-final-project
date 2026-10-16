"""Make Goal Force's bundled diffsynth tolerate an unusable optional FlashAttention build.

The shared venv ships a FlashAttention-3 module compiled against CUDA 13; importing it raises
ImportError (missing libcudart.so.13), but diffsynth only catches ModuleNotFoundError, so
`import diffsynth` aborts before reaching its SDPA fallback. Idempotent.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal-force-root", type=Path, required=True)
    args = parser.parse_args()
    changed = 0
    for path in sorted((args.goal_force_root / "diffsynth").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "import flash_attn" not in text or "except ModuleNotFoundError:" not in text:
            continue
        path.write_text(text.replace("except ModuleNotFoundError:", "except (ModuleNotFoundError, ImportError):"),
                        encoding="utf-8")
        changed += 1
    print(f"patched {changed} diffsynth optional-attention import file(s)")


if __name__ == "__main__":
    main()
