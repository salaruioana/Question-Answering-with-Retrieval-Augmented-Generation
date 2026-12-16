"""Single source of truth for where pipeline files live.

Every script takes ``--root``. On Colab, point it to the shared Google Drive folder, e.g.
``--root /content/drive/MyDrive/rag-nq``, so that outputs survive disconnects and the whole
team reads the same files.

Layout under ``root``::

    questions.jsonl                     evaluation questions            (scripts/01)
    corpus/passages.jsonl               retrieval sub-corpus            (scripts/02)
    corpus/stats.json                   how the corpus was built        (scripts/02)
    downloads/                          cached raw downloads (DPR files)
    index/bm25/                         saved BM25 index                (scripts/03)
    index/dpr/                          DPR passage embeddings (shards) (scripts/03)
    runs/retrieval/<retriever>.jsonl    top-N hits per question         (scripts/03)
    runs/predictions/<run>.jsonl        generated answers               (scripts/04)
    results/                            tables, per-question scores     (scripts/05)
    results/figures/                    plots                           (scripts/06)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path

    def __init__(self, root: str | Path):
        object.__setattr__(self, "root", Path(root))

    # --- inputs -------------------------------------------------------------
    @property
    def questions(self) -> Path:
        return self.root / "questions.jsonl"

    @property
    def corpus(self) -> Path:
        return self.root / "corpus" / "passages.jsonl"

    @property
    def corpus_stats(self) -> Path:
        return self.root / "corpus" / "stats.json"

    @property
    def downloads(self) -> Path:
        return self.root / "downloads"

    # --- indexes ------------------------------------------------------------
    @property
    def bm25_index(self) -> Path:
        return self.root / "index" / "bm25"

    @property
    def dpr_index(self) -> Path:
        return self.root / "index" / "dpr"

    # --- runs ---------------------------------------------------------------
    @property
    def retrieval_dir(self) -> Path:
        return self.root / "runs" / "retrieval"

    @property
    def predictions_dir(self) -> Path:
        return self.root / "runs" / "predictions"

    def retrieval_run(self, name: str) -> Path:
        return self.retrieval_dir / f"{name}.jsonl"

    def prediction_run(self, name: str) -> Path:
        return self.predictions_dir / f"{name}.jsonl"

    # --- results ------------------------------------------------------------
    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def figures_dir(self) -> Path:
        return self.root / "results" / "figures"

    def ensure(self) -> "Paths":
        """Create all directories (idempotent)."""
        for d in (
            self.corpus.parent,
            self.downloads,
            self.bm25_index,
            self.dpr_index,
            self.retrieval_dir,
            self.predictions_dir,
            self.results_dir,
            self.figures_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        return self
