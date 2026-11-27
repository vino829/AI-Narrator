"""Text normalization and character error rate (CER).

Both reference and ASR hypothesis are normalized the same way before scoring:
  1. Unicode NFKC (full-width letters/digits -> half-width);
  2. Traditional (Taiwan) -> Simplified with OpenCC `tw2s` (Paraformer-zh
     outputs Simplified; the input JSON is Traditional). `tw2s` rather than
     `t2s`: t2s leaves Taiwan-standard 著 in 看著 unconverted (ASR writes 着).
     Not `tw2sp`: its phrase replacement (計程車 -> 出租车) would add errors
     the speech does not contain;
  3. keep only letters and digits (Unicode categories L* and N*): punctuation,
     quotes and whitespace are dropped, as in the Seed-TTS-eval protocol;
  4. lowercase.

Not normalized (known limitation): Arabic vs Chinese numerals ("3" vs "三"),
so a number written in digits can count as an error.
"""

import unicodedata
from functools import lru_cache


@lru_cache(maxsize=1)
def _t2s():
    import opencc

    return opencc.OpenCC("tw2s")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _t2s().convert(text)
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in "LN").lower()


def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein distance over characters (substitutions + deletions + insertions)."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float | None:
    """Character error rate after normalization; None if the reference is empty.

    Can exceed 1.0 when the hypothesis has many insertions (e.g. hallucination).
    """
    ref = normalize(reference)
    if not ref:
        return None
    return edit_distance(ref, normalize(hypothesis)) / len(ref)
