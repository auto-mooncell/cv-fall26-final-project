"""Make the official Wan2.2 checkout tolerate an unusable optional FlashAttention.

Some cluster environments expose a FlashAttention-3 Python module compiled
against a different CUDA runtime.  Wan's upstream import catches only a
missing module, so it aborts before reaching its built-in PyTorch SDPA
fallback.  This small, idempotent runtime patch broadens that exception.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def patch(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    old = "except ModuleNotFoundError:"
    new = "except (ModuleNotFoundError, ImportError):"
    if old not in text:
        return False
    path.write_text(text.replace(old, new), encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wan-root", type=Path, required=True)
    args = parser.parse_args()
    files = [
        args.wan_root / "wan" / "modules" / "attention.py",
        args.wan_root / "wan" / "utils" / "prompt_extend.py",
    ]
    changed = sum(patch(path) for path in files if path.exists())
    print(f"patched {changed} Wan2.2 optional-attention import file(s)")


if __name__ == "__main__":
    main()
