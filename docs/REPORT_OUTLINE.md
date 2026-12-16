# Report outline (NeurIPS template, 8–10 pages incl. references)

Mirrors the course guidelines. Owner in brackets; figures/tables come from `results/`.

1. **Abstract**: problem, method, headline numbers (best RAG vs closed-book). [C]
2. **Introduction / motivation**: hallucination, why retrieval helps, contributions list. [C]
3. **Background**: open-domain QA; BM25; DPR bi-encoder; RAG-Sequence vs RAG-Token
   (marginalisation equations); FiD in one paragraph. [A: retrieval, B: RAG]
4. **Methodology**
   - 4.1 Dataset: NQ-open test set, 1,000-question sample, answer normalisation. [A]
   - 4.2 Corpus: pooled sub-corpus, table from `corpus/stats.json`, why pooling, its limits. [A]
   - 4.3 Retrievers: BM25 (bm25s, k1/b), DPR + exact FAISS, oracle (+ hybrid). [A]
   - 4.4 Reader: HF RAG checkpoints used as readers over our runs, doc-score modes, decoding
     (beam 4, max length). Architecture figure. [B]
   - 4.5 Baselines: closed-book T5, generator without passages, oracle passage. [B]
   - 4.6 Evaluation: EM, F1, Recall@k, 95% bootstrap CIs, paired bootstrap tests. [C]
5. **Experiments & results**
   - Main table: EM/F1 for all models × retrievers × k, with baselines. [C]
   - Fig: EM vs k (`em_vs_k.png`). Fig: Recall@k (`recall_at_k.png`). [C]
   - Retrieval ↔ answer quality: `recall_vs_em.png` + significance table. [C]
   - Sub-corpus vs full Wikipedia: recall of `dpr_fullwiki`/`bm25_fullwiki` vs ours. [A]
6. **Analysis**: error breakdown (`error_breakdown.png`), curated examples of retrieval failures
   and of hallucination despite good passages; what works, where it struggles, why. [C + all]
7. **Conclusion & future work**: fine-tuning, full-corpus index, FiD, rerankers. [C]
8. **Division of work**: one paragraph per member. [all]
9. **References**: NQ, DPR, RAG, FiD, BM25, T5 closed-book (Roberts et al.), Pyserini, HF. [all]
