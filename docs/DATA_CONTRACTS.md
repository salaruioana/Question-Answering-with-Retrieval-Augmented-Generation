# Data contracts

These file formats are the interfaces between the three roles. As long as each stage writes
exactly this, the stages can be built and tested independently. Validators live in
`src/ragqa/io_utils.py` (`validate_*`); every loader calls them, so a wrong format fails
immediately with a clear message.

All files are UTF-8 JSONL (one JSON object per line) and live under `--root`
(the shared Google Drive folder, see `src/ragqa/paths.py`).

| File | Written by | Read by |
|---|---|---|
| `questions.jsonl` | A (`01_prepare_questions.py`) | everyone |
| `corpus/passages.jsonl`, `corpus/stats.json` | A (`02_build_corpus.py`) | A, B, C |
| `runs/retrieval/<retriever>.jsonl` | A (`03_retrieve.py`) | B, C |
| `runs/predictions/<run>.jsonl` | B (`04_generate.py`) | C |
| `results/*` | C (`05_evaluate.py`, `06_plots.py`) | everyone, report |

## questions.jsonl
```json
{"qid": "nq-validation-00012", "question": "who wrote the song i will survive", "answers": ["Freddie Perren", "Dino Fekaris"]}
```
`qid` is stable (position in the NQ-open split). `answers` = all acceptable gold answers.

## corpus/passages.jsonl
```json
{"pid": "1852133", "title": "I Will Survive", "text": "\"I Will Survive\" is a song first performed by ..."}
```
`pid` = DPR's psgs_w100 passage id as a string (no `wiki:` prefix).

## runs/retrieval/<retriever>.jsonl
```json
{"qid": "nq-validation-00012", "method": "dpr", "hits": [{"pid": "1852133", "score": 81.2, "rank": 1}, ...]}
```
Ranks are 1-based and strictly increasing. Keep up to 100 hits (recall@100); generation uses the
first k. Names in use: `bm25`, `dpr`, `hybrid_rrf`, `oracle` (sub-corpus) and `bm25_fullwiki`,
`dpr_fullwiki` (full Wikipedia, for reference only).

## runs/predictions/<run>.jsonl
```json
{"qid": "nq-validation-00012", "prediction": "dino fekaris", "model": "rag-sequence", "retriever": "dpr", "k": 5, "doc_scores": "dense", "pids": ["1852133", "..."]}
```
`model` in {`rag-sequence`, `rag-token`, `t5-closed-book`, `rag-no-context`, ...}. Closed-book runs
use `retriever: "none"`, `k: 0`, `pids: []`. Run name convention:
`<model>__<retriever>__k<k>[__<doc_scores>]`.

## Changing a contract
Only with the whole team's agreement: update this file, the validator, and the tests in the same commit.
