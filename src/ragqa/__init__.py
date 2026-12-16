"""RAG question answering on NQ-open (TU Wien 192.151 Introduction to Deep Learning, Project 10).

Package layout
--------------
paths.py         where every file of the pipeline lives (one place, shared by all scripts)
io_utils.py      JSONL reading/writing + validators for the data contracts (docs/DATA_CONTRACTS.md)
text.py          answer normalisation and "does this passage contain the answer" matching
metrics.py       EM, F1, Recall@k, bootstrap confidence intervals
data.py          NQ-open questions, DPR files, sub-corpus construction helpers
analysis.py      error categories (retrieval failure vs generation failure)
retrieval/       BM25, DPR + FAISS, hybrid fusion                      (role A)
generation/      HF RAG reader and closed-book baselines               (role B)
"""

__version__ = "0.1.0"
