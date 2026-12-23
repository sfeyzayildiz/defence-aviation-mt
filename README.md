# Turkish–English MT for defence and aviation abstracts

[![tests](https://github.com/sfeyzayildiz/defence-aviation-mt/actions/workflows/tests.yml/badge.svg)](https://github.com/sfeyzayildiz/defence-aviation-mt/actions/workflows/tests.yml)

Does fine-tuning make a translation model safer to use on technical text, or does it only raise the
quality scores?

I built a Turkish–English parallel corpus from DergiPark journal abstracts and compared three open
models, a LoRA fine-tune of NLLB-200, a simple punctuation fix and a retrieval-augmented local LLM
(TranslateGemma 4B with FAISS). Besides the usual quality scores, I counted critical errors:
missing or changed numbers, percentages, units and acronyms. I also tested whether the models keep
"safety" and "security" apart.

**Main findings**

1. LoRA raised BLEU by 2.3 points on the test set (articles from 2026) but did not reduce critical
   errors there. On the validation articles (2010–2025, like the training data) it did reduce them.
   So this improvement did not show on newer articles.
2. For the base model, normalising punctuation before translation halved the confirmed critical
   errors on the test set, with no training. The gain is narrow: it comes almost entirely from the 37
   test sentences (of 878) with a long dash. Elsewhere the rate barely changes (2.1% to 2.0%).
   On 828 training sentences where the fix changes the input, errors fell from 80 to 63 (p = 0.021).
3. The LoRA model wrote "security" for `emniyet` (safety) in 13 of 38 sentences it was not trained on
   (12 in each of two more training runs); the base model did so in 8. The LoRA model has the best BLEU, chrF++ and COMET of all NLLB
   variants, so these scores do not show the problem.
4. A local 4B LLM (TranslateGemma) with three similar training pairs in the prompt (LaBSE + FAISS)
   scores higher on the test set than the LoRA model: BLEU 42.4 against 40.1. Critical errors are about
   the same. Three random pairs already give about half of the LLM's gain in chrF++.
5. Translating a sentence again when a rule-based check flags it cuts the `emniyet` errors of the LoRA
   model from 13 to 6 of 38, with no loss in BLEU. The check and this count use the same rule, so this
   is not an independent test: it shows that in 7 cases the model had a better answer among its
   candidates.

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

The error rates come from a rule-based detector. It finds an estimated 44% of the real errors (95% CI
31–66%, from AI-assisted labels, see [Limitations](#limitations)), so the real rates are probably higher.

"Confirmed" means the missing item also appears in the reference translation. Score tables, intervals
and tests are in [`docs/results/`](docs/results). The sacreBLEU p-values there are one-sided, the
intervals two-sided. LoRA: r = 16 on all attention projections, 3 epochs, 8,525 training pairs (7,611
sentences and 914 titles), 11 minutes on a T4 GPU for M4norm.

- The punctuation fix lowers confirmed critical errors for both NLLB and the LoRA model (exact
  McNemar test, Holm-corrected p < 0.001). I found the problem on this same test set, so this result
  is exploratory and needs a new test set to confirm it.
- The two cases are not the same. M2norm is M2 with a different input. M4norm was trained again on
  normalised text, so its gain over M4 mixes the input fix with the new training run.
- LoRA alone raises them from 4.1% to 5.1%. This is not significant after correction (p = 0.157),
  but the rise in all flagged errors, 5.2% to 7.1%, is (p = 0.006).
- M4norm against plain NLLB (2.5% against 4.1%) is not significant after correction (p = 0.060).
- With the punctuation fixed on both sides (M2norm against M4norm), LoRA still has more flagged errors,
  3.3% against 4.7% (p = 0.012). This comparison was not in the corrected family; with it, p would be
  0.059. Confirmed errors do not differ clearly (18 against 22).

The sentences of one abstract are not independent, so I also resampled whole articles (129) instead of
sentences ([all differences](docs/results/article_level.csv)):

| Change | BLEU | Confirmed critical errors (points) |
|---|---:|---:|
| LoRA (M2 → M4) | +2.3 [1.6, 3.0] | +1.0 [0.0, 2.2] |
| Punctuation fix (M2 → M2norm) | 0.0 [−0.2, 0.1] | −2.1 [−3.2, −1.1] |
| Punctuation fix and retraining (M4 → M4norm) | +0.1 [−0.2, 0.4] | −2.6 [−3.8, −1.6] |

*Difference and 95% interval. The conclusions stay the same.*

**Validation set.** The same models on 1,022 pairs from 174 articles of 2010–2025:

| Model | BLEU | chrF++ | Confirmed critical errors |
|---|---:|---:|---:|
| M2 NLLB-200 600M | 36.19 | 61.97 | 16 |
| M2norm | 36.17 | 62.00 | 11 |
| M4 | 40.99 | 66.32 | 6 |
| M4norm | 41.17 | 66.53 | 3 |

LoRA helps more here than on the test set, and it lowers the errors (M2norm against M4norm: 9 fixed, 1
new, p = 0.022). The LoRA checkpoints were picked on these pairs, which favours LoRA a little. Another
difference is the year: the training data ends in 2025 and the test articles are from 2026.

**Other seeds.** I trained M4norm two more times with [`lora_seeds.ipynb`](notebooks/lora_seeds.ipynb);
only the seed changed ([all scores](docs/results/lora_seeds.csv)):

| Run | BLEU, test | Flagged errors, test | Confirmed errors, test | Confirmed errors, validation | `emniyet` → security (of 38) |
|---|---:|---:|---:|---:|---:|
| M2norm (no LoRA) | 37.64 | 29 | 18 | 11 | 8 |
| M4norm, seed 42 | 40.06 | 41 | 22 | 3 | 13 |
| M4norm, seed 43 | 40.10 | 37 | 19 | 3 | 12 |
| M4norm, seed 44 | 39.93 | 40 | 21 | 4 | 12 |

The three runs agree: LoRA raises BLEU, does not lower the confirmed errors on the test set, and lowers
them on the validation set. The same 10 `emniyet` sentences are wrong in all three. All other tables use
seed 42.

**Does the punctuation fix hold elsewhere?** I found it on the test set, so I
wrote down a test first and then ran it on training sentences. Plain NLLB was not fine-tuned on them,
but I cannot know whether they were in its original training data. The test passed: 80 confirmed errors
became 63 (33 fixed, 16 new, p = 0.021). The effect is smaller than on the test set, and clear only for
long dashes. Details: [`docs/punctuation_check.md`](docs/punctuation_check.md).

**Why it happens:** the NLLB-200 tokenizer has no token for curly quotes and long dashes. They
become `<unk>` and disappear, so `201–202 rpm` turns into `201202 rpm`. About 10% of the training
targets contained such characters, so LoRA also learned to drop them.

## Safety or security?

In Turkish aviation terms `emniyet` is safety (accidents) and `güvenlik` is security (deliberate
acts). [`benchmarks/safety_security_v1.csv`](benchmarks/safety_security_v1.csv) lists 174 corpus
sentences where the human translation is clear. An output counts as confused when it has only the
other word. The `güvenlik` part leaves out many sentences: in aviation abstracts the human translators
themselves wrote "safety" for it in 38 of 97 sentences.

The table uses the 55 sentences outside the LoRA training data. 25 of them are validation sentences,
which were used to pick the LoRA checkpoint ([scores](docs/results/rag_unseen.csv)):

| Model | `emniyet` → security (of 38) | `güvenlik` → safety (of 17) | chrF++ |
|---|---:|---:|---:|
| M2norm (NLLB) | 8 | 4 | 66.7 |
| M4norm (LoRA) | 13 | 0 | **70.6** |
| TranslateGemma 4B (LLM, no examples) | 4 | 6 | 63.9 |

- LoRA did not make fewer mistakes, it moved them to one side: 9 sentences changed from "safety" to
  "security" and none the other way. Five of these became wrong and four became right.
- The set is small (the 38 `emniyet` sentences come from 19 articles), and four of the five new errors
  are test sentences where I first noticed the problem. This is a lead to follow, not proof that LoRA causes it.
- The three systems make 12, 13 and 10 mistakes in total. That is too close to rank them.

## Retrieval-augmented LLM

Does showing similar translations help a local LLM, TranslateGemma 4B, keep `emniyet` and `güvenlik`
apart? I translated every sentence with three prompts: no examples (`plain`), three random training
pairs (`random`) and the three most similar training pairs (`rag`, LaBSE vectors with FAISS). Pairs
from the sentence's own article are never shown.

| Prompt | BLEU | chrF++ | Confirmed critical errors | Safety/security confusions (of 174) |
|---|---:|---:|---:|---:|
| `plain` | 37.74 | 66.20 | 2.1% | 32 |
| `random` | 40.79 | 67.52 | 2.2% | 33 |
| `rag` | **42.38** | **68.72** | 1.9% | 23 |

*The first three scores use the 878 test sentences, the last one the 174 safety/security sentences.*

- **Against LoRA:** `rag` is ahead of M4norm on the test set by 2.3 BLEU [1.1, 3.6] and 2.4 chrF++
  [1.6, 3.2]; confirmed critical errors do not differ (17 against 22, p = 0.47). TranslateGemma is a
  larger model and may have seen some of the abstracts. On the 55 sentences above M4norm has the higher
  chrF++, so the order can change with the articles. I added this comparison after seeing the results
  ([scores](docs/results/rag_systems.csv), [tests](docs/results/rag_system_tests.csv)).

- **Safety and security:** confusions fell from 32 to 23, but this did not pass the test I had fixed
  before the runs with examples (exact McNemar, p = 0.093). I do not claim an improvement.
- **Quality:** chrF++ rose by 2.5 points [2.1, 3.0]. Random examples already give about half of that.
- **Where retrieval fails:** `rag` fixed 16 confusions and caused 7 new ones. LaBSE places the two
  words close together, so an `emniyet` sentence can get `güvenlik` examples.
- **Higher scores are not proof of better translations:** in a small blind check of 30 pairs by
  ChatGPT, whose reasons I read, `plain` was preferred 12 times, `rag` 7 times, and 11 were ties.

The protocol, all intervals and the error analysis are in [`docs/retrieval.md`](docs/retrieval.md).

## Translation gate

The gate checks a translation without a reference and says why a person should look at it.

```console
$ python -m defence_mt.gate --source "Uçuş emniyeti %15 arttı." --translation "Flight security increased."
percent: percent "15" is not in the translation
term: "emniyeti" means safety, the translation says security
```

It also takes a CSV file (`--input`) and exits with 1 when something is flagged. On the 8,633 human
translations of the training and validation sets it flags 4.5%, partly because some pairs are aligned
wrongly. I wrote
the safety rule after seeing the errors above, so they are not an independent test of it. No flag
does not mean that the translation is correct.

**Second attempt.** When the gate flags a sentence, [`retry.py`](src/defence_mt/retry.py) asks the model
for its 12 best beams and takes the one with the fewest flags. Test and validation sentences together:

| Model | `emniyet` → security (of 38) | Confirmed critical errors, test | BLEU, test |
|---|---:|---:|---:|
| M2norm | 8 → 5 | 18 → 15 | 37.64 → 37.64 |
| M4norm (LoRA) | 13 → 6 | 22 → 15 | 40.06 → 40.16 |

The gate and the error count share their rules, so part of this gain is built in. Among the replaced
sentences the "safety" corrections look right, but some acronym corrections only leave the Turkish
acronym in place (`YZ`, `IHA`), which the check accepts. I also wrote the safety rule after seeing
errors in this set.

The demo shows all steps in the browser, with plain NLLB-200 and the punctuation fix:

```bash
pip install -e '.[models,demo]'
python -m defence_mt.demo
```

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
has the harvesting code, the id, split and hash of every sentence pair
([`corpus_ids_v1.csv`](benchmarks/corpus_ids_v1.csv)) and the test set checksums, not the abstracts.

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
| `src/defence_mt/retry.py`, `demo.py` | second attempt for flagged sentences, browser demo |
| `src/defence_mt/punctuation_check.py`, `seeds.py` | punctuation fix on other data, LoRA training with other seeds |
| `src/defence_mt/audit.py` | sample and scores for checking the critical error detector |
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

To rebuild the corpus from DergiPark and compare it with the published ids:

```bash
scripts/rebuild_corpus.sh
```

It harvests, cleans, aligns and then counts how many of the 9,511 pairs are unchanged. DergiPark changes
over time, so a new harvest will not match completely.

`scripts/reproduce_results.sh` computes the score tables again from the saved model outputs and shows any
difference. The outputs contain translations of the abstracts, so they are not published.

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
  I checked it with AI-assisted labels for 150 test translations; the file showed neither the system
  nor the flag. This is not an independent human check. Three rows were left out as unsure. 43 of 58 flags
  were labelled as real errors, and 32 of 36 confirmed ones.
  The flags are less reliable for the LLM (8 of 19) than for the two NLLB models (35 of 39), so counts of
  all flagged errors should not be compared between them. By these labels the detector finds an estimated
  44% of the real errors (95% CI 31–66%); it misses, for example, acronyms left in Turkish
  ([scores](docs/results/detector_audit.csv)).
- **Safety/security scores are word counts**, not a judgement of each translation.
- **Few seeds:** M4norm was trained three times, M4 only once.
- **Sentences are not independent:** the p-values treat them as if they were. The article-level
  intervals above are the safer ones to read.
- **Cut outputs:** 6 to 8 of the 878 translations of each NLLB model stop in the middle of a
  sentence at the token limit.
- **References:** in 43 of the 878 test pairs the reference itself lacks a number, unit or acronym of the
  source. This is why confirmed errors are reported apart.
- **LLM evaluation scope:** TranslateGemma 4B was tested with one prompt and fixed `k = 3`,
  without COMET scores. Its training data is not known in detail, so it may have seen some of these
  abstracts.
- **Found on test outputs:** I noticed the punctuation problem there, so the normalised models are
  reported as an ablation. The character map was chosen from the training and validation text, not from
  the test set.

## Licences and credits

The code is under the [MIT licence](LICENSE). This does not cover the journal abstracts or the models.

NLLB-200 is CC BY-NC 4.0, so the fine-tuned model is for non-commercial research only. The weights
are not published here. OPUS-MT, COMET and LaBSE are under Apache 2.0, M2M-100 and multilingual-e5
under MIT. TranslateGemma is under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), which
include a prohibited use policy. No model is redistributed here.

By Feyza Yıldız. This started as my term project for BİL482 at İstanbul Medeniyet University. The
safety/security set, the translation gate, the retrieval experiment and the checks on other data were
added after the course version. AI coding tools were used during development.
