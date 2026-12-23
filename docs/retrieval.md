# Translation with retrieved examples

Does selecting similar translations help TranslateGemma 4B distinguish Turkish *emniyet*
from *güvenlik*? Giving a model examples could help even if the examples have little in
common with the input. The random control separates those possibilities.

| Mode | Context before the source sentence |
|---|---|
| `plain` | None |
| `random` | Three training pairs sampled without replacement per query, seed 42 |
| `rag` | Three nearest training pairs by cosine similarity of Turkish LaBSE vectors |

Both example conditions exclude the source article. The search runs over 7,611 training
pairs. A flat FAISS index ranks unit vectors by inner product. For each batch the search
requests three candidates per query plus enough rows to cover the largest excluded
article. After filtering, the best three remain. The closest example goes last, immediately
before the query. Each example is a user turn and an assistant translation.

## Protocol

- The [contrast set](../benchmarks/safety_security_v1.csv) has 174 sentences from 85
  articles. It includes 119 training sentences. TranslateGemma received no fine-tuning
  here. Compare LoRA with other models only on the separate 55-sentence subset.
- The frozen test set has 878 sentences from 129 articles. Thirty also appear in the
  contrast set, so each condition translates 1,022 distinct sentences.
- The primary comparison is `rag` against `plain`. The rule was fixed after a plain
  pilot and before the example runs. Require fewer confusions on the contrast set
  (two-sided exact McNemar p < 0.05) and no significant chrF++ loss on the frozen test
  set (upper endpoint of the paired 95% bootstrap interval at least zero, 1,000 samples,
  seed 12345). A difference compatible with zero does not establish equivalence.
- The two comparisons involving `random` are exploratory, with unadjusted p-values.
  Sentence-level tests can overstate precision when sentences share an article.
  For a sensitivity check, resample 85 whole articles with replacement 5,000 times
  (seed 42), keeping outputs paired, and report the percentile interval for the
  change in confusion rate in percentage points.
- A confusion means the output contains only the opposite term. Report both terms
  present and neither present separately. In the comparison CSV, `fixed` means leaving
  the confused category, even if the new text omits both words. `broken` means entering
  that category. These counts measure word choice and cannot certify a translation.
- BLEU, chrF++, TER, term accuracy and confirmed critical errors use the same evaluation
  code as the main benchmark. Confirmed errors concern missing source items retained in
  the reference. The detector can miss material added from examples.

## Reproduce locally

Supply the original gold tables (`sentence_pairs.parquet` and `test_terms.parquet`).
The corpus, model weights and translations stay outside Git. Start Ollama with
`translategemma:4b` installed. The model runs at temperature 0 with seed 42, an 8,192-token
context and a 400-token output cap. Run embedding and FAISS search in separate processes.

```bash
set -e
pip install -e '.[dev,rag]'
GOLD=data/gold
python -m defence_mt.rag embed --gold "$GOLD"
python -m defence_mt.rag examples --gold "$GOLD"
for mode in plain rag random; do
  python -m defence_mt.rag translate --gold "$GOLD" --mode "$mode"
done
python -m defence_mt.rag score --gold "$GOLD" --report docs/results
```

Each successful translation is appended to a local JSONL file under `data/rag/`.
Repeat a stopped translation step with the same inputs to resume. Use a fresh `--work`
directory for every step if the corpus, prompt, model weights or settings change. The
program checks IDs, model names and examples but cannot detect all changes to their content.
