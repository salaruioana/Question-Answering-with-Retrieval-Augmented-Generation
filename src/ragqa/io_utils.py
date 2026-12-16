"""JSONL helpers and validators for the data contracts between pipeline stages.

The contracts (see docs/DATA_CONTRACTS.md) are what let the three roles work independently:
as long as a stage writes files in the agreed format, the next stage does not care how they
were produced. The ``validate_*`` functions make violations fail loudly and early.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator


# ---------------------------------------------------------------------------
# Generic JSONL
# ---------------------------------------------------------------------------

def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield one dict per non-empty line."""
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from e


def read_jsonl(path: str | Path) -> list[dict]:
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows atomically (temp file + rename), so a crash never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Append rows and flush; used for resumable long runs (generation on Colab)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    return n


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Contract validators
# ---------------------------------------------------------------------------

def _require(row: dict, key: str, typ, where: str) -> None:
    if key not in row:
        raise ValueError(f"{where}: missing field '{key}' in {row!r:.200}")
    if not isinstance(row[key], typ):
        raise ValueError(f"{where}: field '{key}' must be {typ}, got {type(row[key]).__name__}")


def validate_question(row: dict) -> None:
    """{"qid": str, "question": str, "answers": [str, ...]}"""
    _require(row, "qid", str, "question")
    _require(row, "question", str, "question")
    _require(row, "answers", list, "question")
    if not row["answers"] or not all(isinstance(a, str) for a in row["answers"]):
        raise ValueError(f"question {row['qid']}: 'answers' must be a non-empty list of strings")


def validate_passage(row: dict) -> None:
    """{"pid": str, "title": str, "text": str}"""
    for key in ("pid", "title", "text"):
        _require(row, key, str, "passage")


def validate_run_row(row: dict) -> None:
    """{"qid": str, "method": str, "hits": [{"pid": str, "score": float, "rank": int}, ...]}"""
    _require(row, "qid", str, "run")
    _require(row, "method", str, "run")
    _require(row, "hits", list, "run")
    prev_rank = 0
    for h in row["hits"]:
        _require(h, "pid", str, f"run {row['qid']}")
        _require(h, "score", (int, float), f"run {row['qid']}")
        _require(h, "rank", int, f"run {row['qid']}")
        if h["rank"] <= prev_rank:
            raise ValueError(f"run {row['qid']}: ranks must be strictly increasing (1-based)")
        prev_rank = h["rank"]


def validate_prediction(row: dict) -> None:
    """{"qid", "prediction", "model", "retriever", "k", "doc_scores", "pids"}"""
    _require(row, "qid", str, "prediction")
    _require(row, "prediction", str, "prediction")
    _require(row, "model", str, "prediction")
    _require(row, "retriever", str, "prediction")
    _require(row, "k", int, "prediction")
    _require(row, "doc_scores", str, "prediction")
    _require(row, "pids", list, "prediction")


# ---------------------------------------------------------------------------
# Typed loaders (validate on load)
# ---------------------------------------------------------------------------

def load_questions(path: str | Path) -> list[dict]:
    rows = read_jsonl(path)
    for r in rows:
        validate_question(r)
    return rows


def load_corpus(path: str | Path) -> dict[str, dict]:
    """pid -> {"pid", "title", "text"} (insertion order = file order)."""
    corpus: dict[str, dict] = {}
    for r in iter_jsonl(path):
        validate_passage(r)
        corpus[r["pid"]] = r
    return corpus


def load_run(path: str | Path) -> dict[str, list[dict]]:
    """qid -> list of hits sorted by rank."""
    run: dict[str, list[dict]] = {}
    for r in iter_jsonl(path):
        validate_run_row(r)
        run[r["qid"]] = r["hits"]
    return run


def load_predictions(path: str | Path) -> list[dict]:
    rows = read_jsonl(path)
    for r in rows:
        validate_prediction(r)
    return rows
