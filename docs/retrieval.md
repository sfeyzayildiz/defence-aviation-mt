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

## Results

All three conditions ran on an NVIDIA L4 GPU with Ollama `0.40.25` and `translategemma:4b`
(digest `c49d986b0764`), translating 1,022 sentences per mode in 1,102 s total. Aggregate
tables are stored in [`docs/results/rag_groups.csv`](results/rag_groups.csv),
[`docs/results/rag_comparisons.csv`](results/rag_comparisons.csv) and
[`docs/results/rag_scores.csv`](results/rag_scores.csv).

### Safety/security contrast set (174 sentences, 85 articles)

| Mode | `emniyet` (124, 62 art.): correct / confused / both / neither | `emniyet` confusion [95% CI] | `güvenlik` (50, 25 art.): correct / confused / both / neither | `güvenlik` confusion [95% CI] | Total confused |
|---|---:|---:|---:|---:|---:|
| `plain` | 103 / 18 / 1 / 2 | 14.5% [7.7, 21.5] | 35 / 14 / 0 / 1 | 28.0% [10.2, 46.8] | 32 |
| `random` | 103 / 17 / 2 / 2 | 13.7% [6.0, 21.8] | 33 / 16 / 0 / 1 | 32.0% [14.3, 51.2] | 33 |
| `rag` | 109 / 12 / 2 / 1 | 9.7% [3.5, 16.2] | 37 / 11 / 0 / 2 | 22.0% [10.5, 32.2] | 23 |

- **Primary comparison (`rag` vs `plain`):** confusions fell from 32 to 23 (−5.2 percentage
  points, article-level 95% CI [−11.4, +0.6] pp; 16 fixed across 13 articles, 7 broken across
  6 articles; two-sided exact McNemar p = 0.093). Both directions moved downward without
  dropping the term (`neither` stayed at 3), **but the primary test fixed in advance did not
  reach p < 0.05**, so an effect on safety/security confusion is not established at this
  sample size.
- **Exploratory comparisons:** `random` vs `plain` changed 32 to 33 (+0.6 pp, article 95% CI
  [−2.8, +4.0] pp; 5 fixed in 5 articles, 6 broken in 6 articles; unadjusted p = 1.000).
  Direct `rag` vs `random` went from 33 to 23 (−5.7 pp, article 95% CI [−11.6, 0.0] pp;
  15 fixed in 11 articles, 5 broken in 4 articles; unadjusted p = 0.041).
- **LoRA-unseen subset (55 sentences, 27 articles):** for a leak-free comparison with NLLB
  and LoRA, confusions are 10 (`plain`: 4 `emniyet`, 6 `güvenlik`; chrF++ 63.9), 9 (`random`:
  2 / 7; chrF++ 65.2) and 5 (`rag`: 1 / 4; chrF++ 66.3), compared with 12 for M2norm and 13
  for M4norm (`rag` vs `plain` on these 55 sentences: 6 fixed, 1 broken, exact McNemar
  p = 0.125).

### Frozen test set (878 sentences, 129 articles)

| Mode | BLEU | chrF++ | TER | Term accuracy | Confirmed critical errors | chrF++ Δ vs `plain` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `plain` | 37.74 | 66.20 | 55.27 | 90.5% | 2.1% (18/878) | — |
| `random` | 40.79 | 67.52 | 51.55 | 91.2% | 2.2% (19/878) | +1.32 [+0.92, +1.74] |
| `rag` | **42.38** | **68.72** | **49.70** | **91.5%** | **1.9%** (17/878) | **+2.52 [+2.09, +2.99]** |

- Both example conditions pass the no-loss guard on test-set chrF++, and `rag` improves over
  `plain` by +2.52 chrF++ (+4.64 BLEU).
- Half of the chrF++ gain (+1.32) comes from showing three *random* training abstracts, which
  may pull translation style and length closer to the DergiPark references (mean output length
  drops from 28.0 to 27.4 words against 25.3 in references). Retrieving similar examples adds
  another +1.20 chrF++ [+0.77, +1.62] and +1.59 BLEU [+0.83, +2.27] over `random` (exploratory
  paired bootstrap, p = 0.001).
- Confirmed critical errors stay flat near 2% across all three modes (18, 19 and 17 of 878;
  `plain` vs `rag`: 9 fixed, 8 broken), matching M2norm (2.1%) and M4norm (2.5%).

### Error analysis and checks

- **Why `rag` broke 7 contrast sentences:** all 5 broken `emniyet` sentences received zero
  examples containing *safety* and 1–2 examples containing *security* (four `güvenlik` →
  *security* pairs and one inconsistent training pair where `emniyet` was translated as
  *security*). Both broken `güvenlik` sentences (from one article) also received a *safety*
  example. Dense LaBSE vectors place `emniyet` and `güvenlik` close together, so pure dense
  retrieval does not prevent cross-term neighbours.
- **Example-copying check (1,022 outputs):** scanning all outputs for numbers present in the
  three shown examples and absent from both the Turkish source and `plain` found **0** cases
  in `rag` and **0** in `random`. The 12 acronyms introduced by `rag` from its examples were
  standard domain equivalents (`UAV` for `İHA`, `AI` for `YZ`, `US`/`USA` for `ABD`).
- **Exploratory blind check (30 differing pairs, 15 from the contrast set):** scored blind by
  ChatGPT with rationales read by the author (not an independent human evaluation): `plain` 12,
  `rag` 7, tie 11. None of the flagged extra-information items traced back to copying text
  from the retrieved examples, though `rag` introduced a clause inversion on one sentence.
  Higher automatic reference overlap (+2.52 chrF++) therefore does not guarantee higher
  perceived translation adequacy.
- **Near-duplicates:** outside the own article, no training pair repeats a test sentence (character
  n-gram TF-IDF cosine >= 0.9 on either side, the rule used for LoRA). In the contrast set, two
  sentences from different articles nearly repeat each other and were shown as each other's
  example. Without these two, confusions go from 30 to 22 (p = 0.134), so the conclusion is the same.
- **Scope:** results apply only to `translategemma:4b`, this prompt and `k = 3`. COMET was
  not computed for the LLM runs.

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
python -m defence_mt.rag score --gold "$GOLD" --report docs/results  # --nllb adds M2norm, M4norm
```

Each successful translation is appended to a local JSONL file under `data/rag/`.
Repeat a stopped translation step with the same inputs to resume. Use a fresh `--work`
directory for every step if the corpus, prompt, model weights or settings change. The
program checks IDs, model names and examples but cannot detect all changes to their content.
