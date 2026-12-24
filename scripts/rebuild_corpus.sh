#!/bin/sh
# Rebuild the corpus from DergiPark and compare it with the published ids.
#   scripts/rebuild_corpus.sh            harvest, clean, align, verify (the harvest takes a while:
#                                        2.5 seconds between requests)
#   scripts/rebuild_corpus.sh FILE...    skip the harvest and start from these .jsonl files;
#                                        data/bronze/journal_licences.jsonl must exist
# The result is saved in docs/results/rebuild_check.csv.
set -eu
cd "$(git rev-parse --show-toplevel)"
mkdir -p data/bronze data/silver data/gold
if [ $# -eq 0 ]; then
    python -m defence_mt.harvest licences
    python -m defence_mt.harvest records
    set -- data/bronze/harvest_new.jsonl
fi
python - "$@" <<'PY'
import sys

import yaml

config = yaml.safe_load(open('configs/default.yaml', encoding='utf-8'))
config['paths']['harvest_files'] = sys.argv[1:]
with open('data/rebuild.yaml', 'w', encoding='utf-8') as out:
    yaml.safe_dump(config, out, allow_unicode=True, sort_keys=False)
PY
python -m defence_mt.clean --config data/rebuild.yaml
python -m defence_mt.align candidates --config data/rebuild.yaml
python -m defence_mt.corpus_ids verify --pairs data/gold/sentence_pairs.parquet \
    --out data/gold/sentence_pairs_v1.parquet --report docs/results
