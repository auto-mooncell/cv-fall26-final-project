"""Make the official Wan2.2 checkout tolerate optional dependencies Gate 0 does not use.

Some cluster environments expose a FlashAttention-3 Python module compiled
against a different CUDA runtime.  Wan's upstream import catches only a
missing module, so it aborts before reaching its built-in PyTorch SDPA
fallback.  This small, idempotent runtime patch broadens that exception.

The package ``__init__`` also imports the speech-to-video and animate
pipelines unconditionally; those pull in audio/pose dependencies (librosa,
decord, ...) that the TI2V/I2V paths never touch.  Those two imports are made
optional so a missing extra does not abort ``import wan``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

OPTIONAL_PIPELINES = {
    "from .speech2video import WanS2V": "WanS2V",
    "from .animate import WanAnimate": "WanAnimate",
}


def patch(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    old = "except ModuleNotFoundError:"
    new = "except (ModuleNotFoundError, ImportError):"
    if old not in text:
        return False
    path.write_text(text.replace(old, new), encoding="utf-8")
    return True


def patch_package_init(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    changed = 0
    for line, name in OPTIONAL_PIPELINES.items():
        guarded = f"try:\n    {line}\nexcept ImportError:  # optional pipeline, unused by Gate 0\n    {name} = None"
        if guarded in text or line not in text:
            continue
        text = text.replace(line, guarded)
        changed += 1
    if changed:
        path.write_text(text, encoding="utf-8")
    return changed


SDPA_FALLBACK = '''

def flash_attention(*args, **kwargs):
    """Patched entry point: use FlashAttention when installed, otherwise the SDPA path of `attention`.

    Wan's DiT calls `flash_attention` directly and upstream asserts FlashAttention-2 is present,
    which fails on GPUs/envs without it (e.g. B200 without a compatible flash-attn build).
    """
    if FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
        return _flash_attention_fa(*args, **kwargs)
    kwargs.pop("version", None)
    return attention(*args, **kwargs)
'''


def patch_flash_fallback(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if "def _flash_attention_fa(" in text:
        return False
    text = text.replace("def flash_attention(", "def _flash_attention_fa(", 1)
    path.write_text(text + SDPA_FALLBACK, encoding="utf-8")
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
    attn = args.wan_root / "wan" / "modules" / "attention.py"
    if attn.exists():
        print(f"SDPA fallback for flash_attention applied: {patch_flash_fallback(attn)}")
    init = args.wan_root / "wan" / "__init__.py"
    if init.exists():
        print(f"made {patch_package_init(init)} Wan2.2 pipeline import(s) optional")


if __name__ == "__main__":
    main()
