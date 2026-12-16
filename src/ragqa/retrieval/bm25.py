"""Sparse retrieval with BM25 (lexical matching), via the ``bm25s`` library.

BM25 scores a passage by how many query terms it contains, weighted by term rarity (IDF) and
normalised by passage length. It needs no training and no GPU, and is the classic strong
baseline for open-domain QA (it is good at rare names and exact strings, weak at paraphrases).
"""

from __future__ import annotations

import json
from pathlib import Path

from . import Hits


def _stemmer():
    try:
        import Stemmer  # PyStemmer

        return Stemmer.Stemmer("english")
    except ImportError:  # pragma: no cover - stemming is optional
        return None


class BM25Index:
    """BM25 over ``title + text`` of each passage.

    Parameters k1 / b are the usual BM25 hyper-parameters (defaults as in Pyserini/Anserini
    for Wikipedia: k1=0.9, b=0.4).
    """

    def __init__(self, k1: float = 0.9, b: float = 0.4, stem: bool = True):
        self.k1, self.b = k1, b
        self.stemmer = _stemmer() if stem else None
        self.model = None
        self.pids: list[str] = []

    def _tokenize(self, texts: list[str]):
        import bm25s

        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def build(self, pids: list[str], titles: list[str], texts: list[str]) -> "BM25Index":
        import bm25s

        self.pids = list(pids)
        docs = [f"{t} {x}" for t, x in zip(titles, texts)]
        self.model = bm25s.BM25(k1=self.k1, b=self.b)
        self.model.index(self._tokenize(docs), show_progress=False)
        return self

    def search(self, queries: list[str], k: int) -> list[Hits]:
        if self.model is None:
            raise RuntimeError("call build() or load() first")
        k = min(k, len(self.pids))
        idx, scores = self.model.retrieve(self._tokenize(queries), k=k, show_progress=False)
        return [
            [(self.pids[int(i)], float(s)) for i, s in zip(row_i, row_s)]
            for row_i, row_s in zip(idx, scores)
        ]

    # --- persistence (so the index is built once and shared via Drive) -----
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(str(directory / "bm25s"))
        with open(directory / "pids.json", "w") as f:
            json.dump({"pids": self.pids, "k1": self.k1, "b": self.b}, f)

    @classmethod
    def load(cls, directory: str | Path, stem: bool = True) -> "BM25Index":
        import bm25s

        directory = Path(directory)
        with open(directory / "pids.json") as f:
            meta = json.load(f)
        obj = cls(k1=meta["k1"], b=meta["b"], stem=stem)
        obj.model = bm25s.BM25.load(str(directory / "bm25s"))
        obj.pids = meta["pids"]
        return obj
