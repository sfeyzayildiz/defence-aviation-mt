# Turkish–English MT for defence and aviation abstracts

[![tests](https://github.com/sfeyzayildiz/defence-aviation-mt/actions/workflows/tests.yml/badge.svg)](https://github.com/sfeyzayildiz/defence-aviation-mt/actions/workflows/tests.yml)

Does fine-tuning make a translation model safer to use on technical text, or only more fluent?

I built a Turkish–English parallel corpus from DergiPark journal abstracts and compared three open
models, a LoRA fine-tune of NLLB-200, a simple punctuation fix and a retrieval-augmented local LLM
(TranslateGemma 4B with FAISS). Besides the usual quality scores, I counted critical errors:
missing or changed numbers, percentages, units and acronyms. I also tested whether the models keep
"safety" and "security" apart.

**Main findings**

1. LoRA raised BLEU by 2.3 points but did not reduce critical errors.
2. For the base model, normalising punctuation before translation halved the confirmed critical
   errors, with no training. The gain is narrow: it comes almost entirely from the 37 test sentences (of 878) with
   a long dash. Elsewhere the rate barely changes (2.1% to 2.0%).
3. The LoRA model still writes "security" for `emniyet` (safety) in about a third of
   the sentences I tested. BLEU, chrF++ and COMET do not show this.
4. Three similar training pairs in the prompt (LaBSE + FAISS) raise the chrF++ of a local LLM,
   TranslateGemma 4B, by 2.5 points. Three random pairs already give about half of that. Safety and
   security confusions fall from 32 to 23 of 174, but this misses the threshold I had set (p = 0.093),
   so I do not claim that retrieval fixes them.

![BLEU against confirmed critical error rate for four NLLB variants](docs/ablation.png)

## Results

Frozen test set: 878 sentence pairs from 129 articles published in 2026.

| Model | BLEU | chrF++ | COMET | Term accuracy | Confirmed critical errors |
|---|---:|---:|---:|---:|---:|
| M1 OPUS-MT tr-en | 28.28 | 57.01 | 0.854 | 72.9% | 6.3% |
| M3 M2M-100 418M | 30.62 | 60.02 | 0.864 | 79.9% | 3.3% |
| M2 NLLB-200 600M | 37.66 | 64.19 | 0.882 | 85.0% | 4.1% |
| M2norm = M2 + punctuation fix | 37.64 | 64.30 | 0.883 | 84.9% | **2.1%** |
| M4 = M2 + LoRA | 39.95 | 66.10 | 0.885 | **88.2%** | 5.1% |
| M4norm = LoRA trained and run on fixed punctuation | **40.06** | **66.36** | **0.886** | 87.9% | 2.5% |

"Confirmed" means the missing item also appears in the reference translation. All scores, intervals
and tests are in [`docs/results/`](docs/results). The sacreBLEU p-values there are one-sided, the
intervals two-sided.

- The punctuation fix lowers confirmed critical errors for both NLLB and the LoRA model (exact
  McNemar test, Holm-corrected p < 0.001). I found the problem on this same test set, so this result
  is exploratory and needs a new test set to confirm it.
- The two cases are not the same. M2norm is M2 with a different input. M4norm was trained again on
  normalised text, so its gain over M4 mixes the input fix with the new training run.
- LoRA alone raises them from 4.1% to 5.1%. This is not significant after correction (p = 0.157),
  but the rise in all flagged errors, 5.2% to 7.1%, is (p = 0.006).
- M4norm against plain NLLB (2.5% against 4.1%) is not significant after correction (p = 0.060).

The sentences of one abstract are not independent, so I also resampled whole articles (129) instead of
sentences ([all differences](docs/results/article_level.csv)):

| Change | BLEU | Confirmed critical errors (points) |
|---|---:|---:|
| LoRA (M2 → M4) | +2.3 [1.6, 3.0] | +1.0 [0.0, 2.2] |
| Punctuation fix (M2 → M2norm) | 0.0 [−0.2, 0.1] | −2.1 [−3.2, −1.1] |
| Punctuation fix and retraining (M4 → M4norm) | +0.1 [−0.2, 0.4] | −2.6 [−3.8, −1.6] |

*Difference and 95% interval. The conclusions stay the same.*

**Why it happens:** the NLLB-200 tokenizer has no token for curly quotes and long dashes. They
become `<unk>` and disappear, so `201–202 rpm` turns into `201202 rpm`. About 10% of the training
targets contained such characters, so LoRA also learned to drop them.

## Safety or security?

In Turkish aviation terms `emniyet` is safety (accidents) and `güvenlik` is security (deliberate
acts). [`benchmarks/safety_security_v1.csv`](benchmarks/safety_security_v1.csv) lists 174 corpus
sentences where the human translation is clear. An output counts as confused when it has only the
other word.

The table uses the 55 sentences outside the LoRA training data. 25 of them are validation sentences,
which were used to pick the LoRA checkpoint ([scores](docs/results/rag_unseen.csv)):

| Model | `emniyet` → security (of 38) | `güvenlik` → safety (of 17) | chrF++ |
|---|---:|---:|---:|
| M2norm (NLLB) | 8 | 4 | 66.7 |
| M4norm (LoRA) | 13 | 0 | **70.6** |
| TranslateGemma 4B (LLM, no examples) | 4 | 6 | 63.9 |

- LoRA did not make fewer mistakes, it moved them to one side: 9 sentences changed from "safety" to
  "security" and none the other way. Five of these became wrong and four became right.
- The set is small, and four of the five new errors are test sentences where I first noticed the
  problem. This is a lead to follow, not proof that LoRA causes it.
- The three systems make 12, 13 and 10 mistakes in total. That is too close to rank them.

## Retrieval-augmented LLM

Can showing similar training translations help TranslateGemma 4B separate `emniyet` and `güvenlik`
without harming test-set quality? Using an exact FAISS inner-product index over Turkish LaBSE
vectors of the 7,611 training pairs (always excluding the query's own article), I compared zero-shot
(`plain`), three random examples (`random`) and three nearest neighbours (`rag`) on all 1,022
sentences of the frozen test set and contrast set. Full protocol, intervals and error analysis are
in [`docs/retrieval.md`](docs/retrieval.md) and [`docs/results/`](docs/results).

| TranslateGemma 4B mode | Test BLEU (878) | Test chrF++ (878) | Term acc. | Confirmed critical errors | `emniyet` confused (of 124) | `güvenlik` confused (of 50) | Total confused (174) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `plain` | 37.74 | 66.20 | 90.5% | 2.1% (18) | 18 | 14 | 32 |
| `random` (3 examples) | 40.79 | 67.52 | 91.2% | 2.2% (19) | 17 | 16 | 33 |
| `rag` (3 nearest) | **42.38** | **68.72** | **91.5%** | **1.9%** (17) | **12** | **11** | **23** |

- **Primary test, fixed before the runs with examples (`rag` vs `plain`):** confusions fell from 32 to 23 (−5.2 pp,
  article-level 95% CI [−11.4, +0.6] pp; 16 fixed across 13 articles, 7 broken across 6 articles;
  exact McNemar **p = 0.093**), without dropping the terms (`both` 1→2, `neither` 3→3). Because
  p ≥ 0.05, a safety/security improvement is **not** established at this sample size.
- **Random control (exploratory):** `random` vs `plain` was flat (32→33, p = 1.000); direct `rag`
  vs `random` fell from 33 to 23 (15 fixed, 5 broken; unadjusted p = 0.041, article CI [−11.6,
  0.0] pp). On the 55-sentence LoRA-unseen subset, confusions were 10 (`plain`), 9 (`random`) and
  5 (`rag`; p = 0.125 vs `plain`).
- **Frozen test set (878 sentences):** `rag` raised chrF++ by +2.52 [+2.09, +2.99] over `plain`.
  Half came from `random` examples (+1.32 [+0.92, +1.74], perhaps through style and length) and half from
  retrieval (+1.20 [+0.77, +1.62] over `random`, exploratory). Confirmed critical errors stayed
  flat (~2%).
- **Why 7 contrast sentences broke:** all 5 broken `emniyet` queries retrieved zero *safety*
  examples and 1–2 *security* examples (dense LaBSE treats `emniyet` and `güvenlik` as
  near-synonyms). Scanning all 1,022 outputs found **0** numbers copied from retrieved examples;
  however, in an exploratory AI-assisted blind check of 30 differing pairs (ChatGPT, rationales
  read by the author; not an independent human study), `plain` was still preferred 12–7 (11 ties),
  showing that higher BLEU/chrF++ does not guarantee better perceived adequacy.

## Translation gate

The gate checks a translation without a reference and says why a person should look at it.

```console
$ python -m defence_mt.gate --source "Uçuş emniyeti %15 arttı." --translation "Flight security increased."
percent: percent "15" is not in the translation
term: "emniyeti" means safety, the translation says security
```

It also takes a CSV file (`--input`) and exits with 1 when something is flagged. On 8,633 human
translations it flags 4.5%, which shows how often it would ask for a check on normal text. I wrote
the safety rule after seeing the errors above, so they are not an independent test of it. No flag
does not mean that the translation is correct.

## Data

| Step | Count |
|---|---:|
| Harvested records | 6,420 |
| Records in the 27 selected journals | 2,853 |
| Valid articles with both abstracts | 1,615 |
| Aligned sentence pairs | 9,511 |
| Train / validation / test pairs | 7,611 / 1,022 / 878 |

Sentences are aligned inside each article with LaBSE and mutual nearest neighbours. Splits are made
by article, and the test set holds only 2026 articles to limit leakage.

The [data report](docs/data_report.md) shows the loss per journal, the alignment check, the licences
and where the reference translations are not consistent.

**The corpus is not included.** Of the 27 journals, 11 show a CC BY-NC type licence and 16 show no
licence on their journal page. A script read these; I have not checked them by hand. The repository
has the harvesting code, sentence ids and the test set checksums, not the abstracts.

## Pipeline

DergiPark OAI-PMH → DuckDB / Parquet (bronze, silver, gold) → LaBSE alignment → glossary → LoRA →
evaluation

| Path | Content |
|---|---|
| `src/defence_mt/harvest.py` | OAI-PMH harvester and licence extraction |
| `src/defence_mt/clean.py`, `sql/` | cleaning and DuckDB tables |
| `src/defence_mt/align.py`, `thresholds.py` | sentence alignment and threshold choice |
| `src/defence_mt/glossary.py`, `terms.py` | term glossary and term accuracy lists |
| `src/defence_mt/lora.py`, `punctuation.py` | fine-tuning and the punctuation fix |
| `src/defence_mt/evaluate.py`, `critical.py` | metrics, significance tests, critical errors |
| `src/defence_mt/safety_set.py`, `gate.py` | safety/security set and the translation gate |
| `src/defence_mt/retrieval.py`, `rag.py` | FAISS retrieval (article-excluded) and RAG evaluation |
| `src/defence_mt/data_report.py`, `report.py` | write the data report, the figure and `docs/results/` |
| `notebooks/bil482_project.ipynb` | the full experiment on Colab (in Turkish, needs the data) |

## Run

Python 3.10 or newer.

```bash
pip install -e '.[dev,models,rag]'
pytest
```

Tests that need the corpus or model weights are skipped. On a Mac, PyTorch and FAISS can crash when
both are loaded in one process; `OMP_NUM_THREADS=1` avoids this. The commands in `rag.py` keep them
apart.

To collect the data yourself:

```bash
mkdir -p data/bronze data/silver data/gold
python -m defence_mt.harvest licences
python -m defence_mt.harvest records
# set paths.harvest_files in configs/default.yaml to data/bronze/harvest_new.jsonl
python -m defence_mt.clean
python -m defence_mt.align candidates
```

DergiPark changes over time, so a new harvest will not match the frozen test set exactly.

## Related work

None of the parts is new on its own:

- [SALTED](https://aclanthology.org/2022.findings-emnlp.379) (Raunak et al., 2022) uses rule-based
  detectors to find rare translation errors, including numbers and units.
- Turkish–English corpora have been built from abstracts before: from cardiology journals
  ([Doğru et al., 2018](https://ddd.uab.cat/pub/caplli/2018/196871/dogru_martin-mor_aguilar-amat.pdf);
  [TRENCARD](https://arxiv.org/abs/2409.02667)) and from postgraduate theses
  ([Sel et al., 2021](https://dergipark.org.tr/en/pub/bbd/article/990959)).
- Gaps in the NLLB-200 vocabulary have been reported, for example for
  [Chinese characters](https://community.libretranslate.com/t/finetuning-and-curating-nllb-200-with-opennmt-py/697).

This project puts them together for defence and aviation text and asks what fine-tuning and a simple
input fix each do to such errors. The safety/security set and the gate were made for this project.

## Limitations

- **Alignment noise:** on 60 hand-labelled pairs, precision was 0.84 (95% CI 0.73–0.93). Some
  training pairs and test references are therefore wrong.
- **Critical error detector:** rule-based, covers only numbers, percentages, units and acronyms.
  I checked the 20 outputs flagged only for LoRA by hand; 16 were real errors. Recall was not
  measured.
- **Safety/security scores are word counts**, not a judgement of each translation.
- **One seed:** each LoRA model was trained once.
- **Sentences are not independent:** the p-values treat them as if they were. The article-level
  intervals above are the safer ones to read.
- **Cut outputs:** 6 to 8 of the 878 translations of each NLLB model stop in the middle of a
  sentence at the token limit.
- **LLM evaluation scope:** TranslateGemma 4B was tested with one prompt and fixed `k = 3`,
  without COMET scores. Its training data is not known in detail, so it may have seen some of these
  abstracts. On the contrast set, the primary test (`rag` vs `plain`,
  p = 0.093) did not reach significance.
- **Found on test outputs:** I noticed the punctuation problem there, so the normalised models are
  reported as an ablation. The character map was chosen from the training data only.

## Licences and credits

The code is under the [MIT licence](LICENSE). This does not cover the journal abstracts or the models.

NLLB-200 is CC BY-NC 4.0, so the fine-tuned model is for non-commercial research only. The weights
are not published here. OPUS-MT, COMET and LaBSE are under Apache 2.0, M2M-100 and multilingual-e5
under MIT. TranslateGemma is under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), which
include a prohibited use policy. No model is redistributed here.

Term project for BİL482 at İstanbul Medeniyet University, by Feyza Yıldız. AI coding tools were
used during development.
