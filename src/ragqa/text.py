"""Text normalisation used by the metrics.

Two different notions of "matching" are standard in open-domain QA and we keep them apart:

* ``normalize_answer`` (SQuAD-style): lowercases, strips punctuation, articles and extra
  whitespace. Used for Exact Match and token F1 between a *predicted answer* and a gold answer.
* ``has_answer`` (DPR-style): does a *passage* contain any gold answer as a contiguous token
  sequence? Used for Recall@k ("was the evidence retrieved?") and for the error analysis.
"""

from __future__ import annotations

import re
import string
import unicodedata

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)
# Letters/digits (any script) -- same spirit as DPR's SimpleTokenizer.
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_answer(s: str) -> str:
    """SQuAD v1.1 normalisation: lower, remove punctuation, articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def answer_tokens(s: str) -> list[str]:
    return normalize_answer(s).split()


def match_tokens(s: str) -> list[str]:
    """Tokenisation for passage/answer matching (unicode-normalised, lowercase, alnum tokens)."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", s).lower())


def has_answer(text: str, answers: list[str]) -> bool:
    """True if any answer appears in ``text`` as a contiguous token sequence.

    Token-level (not substring) matching avoids false positives such as answer "7"
    matching "1977".
    """
    tokens = match_tokens(text)
    if not tokens:
        return False
    for ans in answers:
        a = match_tokens(ans)
        n = len(a)
        if n == 0 or n > len(tokens):
            continue
        first = a[0]
        for i in range(len(tokens) - n + 1):
            if tokens[i] == first and tokens[i : i + n] == a:
                return True
    return False
