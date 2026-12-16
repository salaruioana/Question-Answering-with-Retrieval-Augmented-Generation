#!/usr/bin/env bash
# Full generation grid (role B). Resumable: re-run after a disconnect and finished questions are skipped.
#
#   bash scripts/run_grid.sh /content/drive/MyDrive/rag-nq             # everything
#   bash scripts/run_grid.sh /content/drive/MyDrive/rag-nq rag-token   # only one model (split work across accounts)
set -euo pipefail

ROOT="${1:?usage: run_grid.sh ROOT [model ...]}"
shift || true
MODELS=("${@:-rag-sequence rag-token}")
MODELS=(${MODELS[@]})
RETRIEVERS=(bm25 dpr)
KS=(1 5 10)
cd "$(dirname "$0")/.."

for model in "${MODELS[@]}"; do
  for retriever in "${RETRIEVERS[@]}"; do
    for k in "${KS[@]}"; do
      python scripts/04_generate.py --root "$ROOT" --model "$model" --retriever "$retriever" --k "$k"
    done
  done
  # Upper bound: one answer-containing passage.
  python scripts/04_generate.py --root "$ROOT" --model "$model" --retriever oracle --k 1
  # Ablation: equal passage weights instead of DPR scores.
  python scripts/04_generate.py --root "$ROOT" --model "$model" --retriever dpr --k 5 --doc_scores uniform
done

# Closed-book baselines (run once).
python scripts/04_generate.py --root "$ROOT" --model t5-closed-book
python scripts/04_generate.py --root "$ROOT" --model rag-no-context
