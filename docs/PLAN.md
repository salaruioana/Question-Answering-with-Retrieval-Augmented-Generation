# Project plan: roles, scope, deadlines

**Deadlines (TUWEL):** slides (PDF) **Jan 24, 2027** · report (PDF, NeurIPS template, 8–10 pages) +
public GitHub link **Feb 5, 2027**. Presentation: 15–20 min + 5–10 min discussion.

**Hard rule: no new experiments after Jan 18.** Every number in the slides must exist by then.

## Scope (aiming for full marks)

| Item | Status in the task | Our plan |
|---|---|---|
| NQ-open, EM + token F1, corpus description | required | 1,000 questions from the NQ-open test set; pooled Wikipedia sub-corpus, documented in `corpus/stats.json` |
| RAG with dense retriever + marginalisation | required (RAG **or** FiD) | HF `rag-sequence-nq` **and** `rag-token-nq` (cheap: both pretrained) |
| top-k ∈ {1, 5, 10} | required | full grid, with bootstrap CIs |
| BM25 vs DPR, Recall@k linked to answer quality | required | both retrievers, Recall@{1..100}, recall-vs-EM plot, paired significance tests |
| Failure analysis | optional, but we do it | oracle-passage upper bound + automatic retrieval/generation failure split + hand-picked examples |
| Baselines | expected by report guidelines | closed-book T5 (`t5-large-ssm-nq`), same BART generator without passages, oracle passage |
| Extra ablation | bonus | passage weighting: `dense` vs `uniform` doc scores |
| Hybrid retriever (BM25 + DPR, RRF) | stretch | only if A is on schedule by Jan 11 |
| FiD fine-tuned (Flan-T5-base, few k examples) | stretch | only if B is on schedule by Jan 13, or if the course team says training is expected |

**Open question for the course forum (ask now):** is using pretrained RAG checkpoints without
fine-tuning acceptable, or do they expect a training component? The answer decides whether FiD is
a bonus or a must.

## Roles

### A: Data & Retrieval (Ioana)
Owns: `01_prepare_questions.py`, `02_build_corpus.py`, `03_retrieve.py`, `src/ragqa/retrieval/`, `src/ragqa/data.py`.
- [ ] **Dec 21**: skeleton notebook runs end-to-end on Colab (tiny corpus), shared with the team
- [ ] **Dec 23**: `questions.jsonl` (1,000 q.) + final corpus: DPR pool + BM25 full-Wikipedia pool (Pyserini) + ~100k random passages; `stats.json`
- [ ] **Dec 27**: `bm25` run
- [ ] **Jan 4**: DPR corpus encoding done (resumable, ~1 h / 200k passages on T4), `dpr` run
- [ ] **Jan 6**: `oracle` run; Recall@k sanity check vs `*_fullwiki` runs  **→ milestone M1: retrieval frozen**
- [ ] stretch, Jan 11: `hybrid_rrf`
- [ ] report: Dataset & corpus, Retrieval methods sections

### B: Generation (stronger of the two colleagues)
Owns: `04_generate.py`, `src/ragqa/generation/`, `scripts/run_grid.sh`.
- [ ] **Dec 28**: RAG reader running on the skeleton runs; check outputs by eye
- [ ] **Jan 3**: closed-book baselines (`t5-closed-book`, `rag-no-context`) on the 1,000 questions
- [ ] **Jan 13**: full grid on frozen runs (2 models × 2 retrievers × k∈{1,5,10} + oracle + uniform ablation)  **→ M2: predictions frozen**
- [ ] stretch, Jan 18: FiD fine-tune
- [ ] report: Model architecture (RAG-Sequence vs RAG-Token, marginalisation), generation setup

### C: Evaluation, analysis, integration (the other colleague)
Owns: `05_evaluate.py`, `06_plots.py`, `src/ragqa/metrics.py`, `src/ragqa/analysis.py`, `make_mock_data.py`, tests, report/slides structure.
- [ ] **Dec 23**: run everything on mock data (`make_mock_data.py`), understand outputs
- [ ] **Jan 2**: Overleaf project with the NeurIPS template + section skeleton (`docs/REPORT_OUTLINE.md`); results tables auto-generated from `metrics.csv`
- [ ] **Jan 8**: evaluation on real retrieval runs (Recall@k table + plot)
- [ ] **Jan 16**: final tables, figures, significance, failure analysis with 4–6 curated examples
- [ ] **Jan 21**: slide draft → **Jan 24 submit**
- [ ] report: Experiments/results, analysis, conclusion

### Everyone
- Report: own sections drafted by **Jan 31**, editing pass by **Feb 3**, submit **Feb 4** (1 day buffer).
- Weekly 15-min sync. Anyone blocked > 2 days says so in the group chat.
- Work on branches, small PRs, `pytest -q` must pass before merging.

## Compute notes
- Colab T4 is enough. Generation for 1,000 questions at k=10 is roughly 0.5–1 h per run; the grid is
  ~16 runs, so B and C should split runs across their Colab accounts (`run_grid.sh` takes a subset).
- Everything is written to the shared Drive folder (`--root`) and is resumable.
