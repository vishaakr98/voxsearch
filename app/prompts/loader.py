from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent


@lru_cache
def load(name: str) -> str:
    """One prompt, as the literal it replaced.

    `rstrip("\\n")` rather than `strip()`, and the difference is not cosmetic: every one of these
    prompts ended without a newline, while a file on disk ends with one. Stripping whitespace
    generally would also eat leading indentation, which is a wording change. Only trailing
    newlines go; internal blank lines are load-bearing structure the model reads as sections.

    `encoding="utf-8"` is explicit because one prompt contains an em dash, and a machine whose
    default encoding is not UTF-8 would otherwise mangle it or raise.
    """
    return (_DIR / f"{name}.md").read_text(encoding="utf-8").rstrip("\n")
