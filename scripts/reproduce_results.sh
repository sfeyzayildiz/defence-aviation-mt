#!/bin/sh
# Compute every table of docs/results/ again from the saved model outputs and show what changed.
# No model runs. The outputs contain translations of the abstracts, so they are not published.
#   scripts/reproduce_results.sh GOLD OUTPUTS RAG CHECK RETRY AUDIT
#     GOLD     gold tables (sentence_pairs.parquet, benchmark_test_v1.parquet, ...)
#     OUTPUTS  notebook outputs (predictions/, runs/, validation/, eval/neural/)
#     RAG      outputs of defence_mt.rag
#     CHECK    outputs of defence_mt.punctuation_check
#     RETRY    outputs of defence_mt.retry
#     AUDIT    labels.csv and key.csv of defence_mt.audit
set -eu
[ $# -eq 6 ] || { sed -n '2,11p' "$0" >&2; exit 2; }
gold=$(cd "$1" && pwd) outputs=$(cd "$2" && pwd) rag=$(cd "$3" && pwd) check=$(cd "$4" && pwd)
retry=$(cd "$5" && pwd) audit=$(cd "$6" && pwd)
cd "$(git rev-parse --show-toplevel)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/eval"
cp -R "$outputs/eval/neural" "$work/eval/neural"
python -m defence_mt.evaluate run --data "$gold" --results "$outputs" --out "$work/eval"
python -m defence_mt.report readme --results "$work" --docs "$work/docs"
cp "$work"/docs/results/*.csv docs/results/
python -m defence_mt.rag score --gold "$gold" --work "$rag" --nllb "$outputs" --report docs/results
python -m defence_mt.punctuation_check score --pairs "$gold/sentence_pairs.parquet" \
    --outputs "$outputs" --work "$check" --report docs/results
python -m defence_mt.retry score --data "$gold" --out "$retry" --report docs/results
python -m defence_mt.audit score --folder "$audit" --report docs/results
if git diff --exit-code --stat -- docs/results; then
    echo 'docs/results is unchanged'
fi
