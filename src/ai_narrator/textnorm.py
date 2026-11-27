"""Text preparation for the TTS model.

The input JSON keeps the author's Traditional Chinese; the model receives a
derived "spoken" text:

  1. lexicon: per-project pronunciation overrides (<project>/lexicon.json),
     e.g. {"柏油": "博油"} to force the Taiwan reading bó. Longest key wins.
  2. script: Traditional (Taiwan) -> Simplified with OpenCC `tw2s`
     (config generation.text_script). VoxCPM2 is trained mostly on
     Simplified text and misreads some Traditional characters whose
     Simplified form differs, e.g. 乾 in 乾脆 read as qián (乾坤) instead of
     gān (干脆), or 菸. `tw2s` is phrase-aware (乾坤 and 著名 are kept) and does
     not swap Taiwan vocabulary (計程車 stays 计程车, unlike `tw2sp`).

VoxCPM2 tokenizes Chinese one character at a time and has no pinyin input,
so pronunciation can only be steered through the characters themselves.
"""

import json
from functools import lru_cache
from pathlib import Path

LEXICON_NAME = "lexicon.json"


@lru_cache(maxsize=1)
def _tw2s():
    import opencc

    return opencc.OpenCC("tw2s")


def to_simplified(text: str) -> str:
    return _tw2s().convert(text)


def apply_lexicon(text: str, lexicon: dict[str, str] | None) -> str:
    """Replace every lexicon key, longest keys first, without re-replacing output."""
    if not lexicon or not text:
        return text
    keys = sorted((k for k in lexicon if k), key=len, reverse=True)
    out, i = [], 0
    while i < len(text):
        for k in keys:
            if text.startswith(k, i):
                out.append(lexicon[k])
                i += len(k)
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def to_model_script(text: str, script: str) -> str:
    return to_simplified(text) if script == "simplified" else text


def load_lexicon(project_dir: str | Path) -> dict[str, str]:
    """<project>/lexicon.json ({"written": "spoken"}); {} if absent."""
    from .schemas import Lexicon

    path = Path(project_dir) / LEXICON_NAME
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return Lexicon.model_validate(data).root
