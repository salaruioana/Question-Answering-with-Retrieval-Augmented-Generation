# Open-Domain QA with Retrieval-Augmented Generation on NQ-open

TU Wien 192.151 Introduction to Deep Learning (2026W), Project 10.
Team: Ioana, Danyil, Nik.

We answer open-domain questions (Natural Questions, NQ-open) with **RAG**: a retriever finds
Wikipedia passages, and a BART generator reads them and writes the answer, marginalising over
passages. We compare it with closed-book baselines, study the effect of the number of passages
k ∈ {1, 5, 10}, compare **BM25 vs DPR** retrieval (linking Recall@k to answer quality) and
separate **retrieval failures** from **generation failures**.

```
question ──► retriever (BM25 | DPR | hybrid | oracle) ──► top-k passages ──► RAG reader (BART) ──► answer
                 │ 03_retrieve.py                              │ 04_generate.py                  │
                 ▼                                             ▼                                 ▼
         runs/retrieval/*.jsonl                       runs/predictions/*.jsonl     05_evaluate.py ─► EM / F1 / Recall@k
                                                                                    06_plots.py   ─► figures
```

## Repository layout
```
src/ragqa/          library code (metrics, data, retrieval/, generation/)
scripts/            01..06 pipeline steps, run_grid.sh, make_mock_data.py
notebooks/          00_skeleton_colab.ipynb: tiny end-to-end run on Colab (start here)
docs/               PLAN.md (roles, deadlines), DATA_CONTRACTS.md (file formats), REPORT_OUTLINE.md
tests/              pytest suite (runs on CPU without downloads)
```

## Quickstart (Colab, GPU runtime)
Open `notebooks/00_skeleton_colab.ipynb` in Colab and run all cells (~30–40 min, tiny corpus).
Manually:
```bash
git clone https://github.com/salaruioana/Question-Answering-with-Retrieval-Augmented-Generation.git && cd Question-Answering-with-Retrieval-Augmented-Generation
pip install -q -r requirements.txt && pip install -q -e .
ROOT=/content/drive/MyDrive/rag-nq          # shared Drive folder = shared data

python scripts/01_prepare_questions.py --root $ROOT --n 1000
python scripts/02_build_corpus.py      --root $ROOT --pool_depth 50 --bm25_fullwiki_pool \
       --psgs https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz --n_random 100000
python scripts/03_retrieve.py          --root $ROOT --method bm25
python scripts/03_retrieve.py          --root $ROOT --method dpr
python scripts/03_retrieve.py          --root $ROOT --method oracle
bash   scripts/run_grid.sh             $ROOT
python scripts/05_evaluate.py          --root $ROOT
python scripts/06_plots.py             --root $ROOT
```
`--bm25_fullwiki_pool` needs `pip install pyserini` and Java 21 (`apt-get install -y openjdk-21-jdk-headless`).

## Experimental setup (summary)
| Component | Choice |
|---|---|
| Questions | 1,000 sampled (seed 42) from the NQ-open test set (HF `nq_open`, `validation` split) |
| Corpus | pooled sub-corpus of DPR's 100-word Wikipedia passages: DPR + BM25 full-Wikipedia top-50 pools + random distractors (`corpus/stats.json`) |
| Sparse retriever | BM25 (`bm25s`, k1=0.9, b=0.4, English stemming + stopwords) |
| Dense retriever | DPR `single-nq` encoders, exact inner-product search (FAISS `IndexFlatIP`) |
| Reader | `facebook/rag-sequence-nq`, `facebook/rag-token-nq` (BART-large), no further training |
| Passage weights | RAG's own question encoder · DPR passage embeddings (`dense`); ablation `uniform` |
| Baselines | `google/t5-large-ssm-nq` closed-book; RAG generator without passages; oracle passage |
| Metrics | EM, token F1 (SQuAD normalisation, max over gold answers), Recall@k, 95% bootstrap CIs, paired bootstrap tests |

## Development
```bash
pip install -r requirements.txt && pip install -e .
pytest -q                                   # must pass before merging
python scripts/make_mock_data.py --root /tmp/mock && python scripts/05_evaluate.py --root /tmp/mock
```
File formats between stages are fixed in `docs/DATA_CONTRACTS.md`. Who does what, and by when:
`docs/PLAN.md`.

## References
Kwiatkowski et al. 2019 (Natural Questions) · Karpukhin et al. 2020 (DPR) · Lewis et al. 2020 (RAG) ·
Izacard & Grave 2021 (FiD) · Roberts et al. 2020 (closed-book T5) · Lin et al. 2021 (Pyserini) ·
Hugging Face Transformers.
