"""Questions (NQ-open), DPR resources and helpers to build the retrieval sub-corpus.

Why a sub-corpus?
-----------------
The standard open-domain QA corpus is DPR's Wikipedia split: 21M passages of 100 words
(``psgs_w100``). Encoding and indexing all of it with DPR needs ~60+ GB and many GPU hours,
which is out of reach on Colab. We therefore build a *pooled* sub-corpus, as is common in IR
evaluation (TREC-style pooling):

1. **DPR pool**  -- top-N passages that DPR retrieved for each evaluation question over the FULL
   Wikipedia (published by the DPR authors, so no compute needed).
2. **BM25 pool** -- top-N passages that BM25 retrieved over the FULL Wikipedia (Pyserini's
   prebuilt Lucene index). Including both pools keeps the BM25-vs-DPR comparison fair; with
   only the DPR pool the corpus would be biased towards DPR.
3. **Distractors** -- random Wikipedia passages (and/or pools of *other* questions), so that the
   retrievers still have to search a realistic haystack.

The report must describe this clearly (number of passages per source -> corpus/stats.json).
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import sys
import urllib.request
from pathlib import Path
from typing import Iterable, Iterator

DPR_NQ_TEST_RESULTS_URL = (
    "https://dl.fbaipublicfiles.com/dpr/data/retriever_results/single/nq-test.json.gz"
)
PSGS_W100_URL = "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"
NQ_OPEN_HF_IDS = ("google-research-datasets/nq_open", "nq_open")


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

def load_nq_open(split: str = "validation") -> list[dict]:
    """Load NQ-open from the Hugging Face hub.

    NQ-open's ``validation`` split (3,610 questions) is the standard NQ-open *test* set used by
    DPR, RAG and FiD, so our numbers are comparable with the papers.
    qid = position in the split, which is stable across runs and team members.
    """
    from datasets import load_dataset

    last_err: Exception | None = None
    for name in NQ_OPEN_HF_IDS:
        try:
            ds = load_dataset(name, split=split)
            break
        except Exception as e:  # noqa: BLE001 - try the next hub id
            last_err = e
    else:
        raise RuntimeError(f"Could not load NQ-open from {NQ_OPEN_HF_IDS}") from last_err

    return [
        {"qid": f"nq-{split}-{i:05d}", "question": r["question"], "answers": list(r["answer"])}
        for i, r in enumerate(ds)
    ]


def sample_questions(rows: list[dict], n: int | None, seed: int = 42) -> list[dict]:
    """Deterministic subsample (sorted by original order). n=None keeps everything."""
    if n is None or n >= len(rows):
        return list(rows)
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in idx]


def question_key(q: str) -> str:
    """Normalised question string used to align NQ-open with DPR's files."""
    return " ".join(q.lower().split()).rstrip("?").strip()


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

def download(url: str, dest: str | Path, chunk: int = 1 << 20) -> Path:
    """Download ``url`` to ``dest`` (skipped if it already exists). Shows a progress bar."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0)) or None
        bar = tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) if tqdm else None
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            out.write(buf)
            if bar:
                bar.update(len(buf))
        if bar:
            bar.close()
    tmp.rename(dest)
    return dest


def ensure_local(path_or_url: str, cache_dir: str | Path) -> Path:
    """Return a local path, downloading into ``cache_dir`` if given a URL."""
    if path_or_url.startswith(("http://", "https://")):
        return download(path_or_url, Path(cache_dir) / path_or_url.rsplit("/", 1)[-1])
    return Path(path_or_url)


def _open(path: str | Path, mode: str = "rt"):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, mode, encoding=None if "b" in mode else "utf-8")
    return open(path, mode, encoding=None if "b" in mode else "utf-8")


# ---------------------------------------------------------------------------
# DPR files
# ---------------------------------------------------------------------------

def normalize_pid(pid) -> str:
    """DPR passage ids appear as '123' or 'wiki:123' depending on the file; use '123'."""
    s = str(pid)
    return s[5:] if s.startswith("wiki:") else s


def iter_dpr_results(path: str | Path) -> Iterator[dict]:
    """Stream DPR's retriever-results JSON (a big list) item by item without loading it all.

    Each item: {"question", "answers", "ctxs": [{"id", "title", "text", "score", "has_answer"}]}
    """
    import ijson

    with _open(path, "rb") as f:
        for item in ijson.items(f, "item"):
            for c in item.get("ctxs", []):
                if "score" in c:
                    c["score"] = float(c["score"])  # ijson yields Decimal
            yield item


def iter_psgs_w100(path: str | Path) -> Iterator[tuple[str, str, str]]:
    """Stream (pid, text, title) from DPR's psgs_w100.tsv(.gz) (21M rows, ~13 GB unzipped)."""
    csv.field_size_limit(sys.maxsize)
    with _open(path, "rt") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)  # header: id, text, title
        for row in reader:
            if len(row) >= 3:
                yield normalize_pid(row[0]), row[1], row[2]


def reservoir_sample(items: Iterable[tuple], m: int, seed: int = 42,
                     exclude: set[str] | frozenset[str] = frozenset()) -> list[tuple]:
    """Uniform sample of m items from a stream of unknown length (item[0] is the id)."""
    rng = random.Random(seed)
    sample: list[tuple] = []
    seen = 0
    for item in items:
        if item[0] in exclude:
            continue
        seen += 1
        if len(sample) < m:
            sample.append(item)
        else:
            j = rng.randrange(seen)
            if j < m:
                sample[j] = item
    return sample


# ---------------------------------------------------------------------------
# Full-Wikipedia BM25 pool (Pyserini, optional)
# ---------------------------------------------------------------------------

def _split_pyserini_contents(contents: str) -> tuple[str, str]:
    """Pyserini's wikipedia-dpr docs store '"Title"\\ntext'."""
    title, _, text = contents.partition("\n")
    return title.strip().strip('"'), text.strip()


def pyserini_bm25_pool(questions: list[dict], depth: int,
                       index_name: str = "wikipedia-dpr-100w",
                       threads: int = 8) -> tuple[dict[str, dict], list[dict]]:
    """BM25 over the full 21M-passage Wikipedia via Pyserini's prebuilt index (~10 GB download).

    Returns (passages pid->{pid,title,text}, run rows in the retrieval-run format).
    Requires ``pip install pyserini`` and Java 21.
    """
    from pyserini.search.lucene import LuceneSearcher

    searcher = None
    for name in (index_name, "wikipedia-dpr"):  # name changed across Pyserini versions
        try:
            searcher = LuceneSearcher.from_prebuilt_index(name)
        except Exception:  # noqa: BLE001
            searcher = None
        if searcher is not None:
            break
    if searcher is None:
        raise RuntimeError("Could not load a Pyserini wikipedia-dpr prebuilt index. "
                           "Check LuceneSearcher.list_prebuilt_indexes().")

    qids = [q["qid"] for q in questions]
    results = searcher.batch_search([q["question"] for q in questions], qids,
                                    k=depth, threads=threads)
    passages: dict[str, dict] = {}
    run_rows: list[dict] = []
    for qid in qids:
        hits = results.get(qid, [])
        run_rows.append({
            "qid": qid,
            "method": "bm25_fullwiki",
            "hits": [{"pid": normalize_pid(h.docid), "score": float(h.score), "rank": r + 1}
                     for r, h in enumerate(hits)],
        })
        for h in hits:
            pid = normalize_pid(h.docid)
            if pid not in passages:
                raw = json.loads(searcher.doc(h.docid).raw())
                title, text = _split_pyserini_contents(raw.get("contents", ""))
                passages[pid] = {"pid": pid, "title": title, "text": text}
    return passages, run_rows
