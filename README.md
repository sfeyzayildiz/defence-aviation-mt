# Turkish–English MT for defence and aviation abstracts

[![tests](https://github.com/sfeyzayildiz/defence-aviation-mt/actions/workflows/tests.yml/badge.svg)](https://github.com/sfeyzayildiz/defence-aviation-mt/actions/workflows/tests.yml)

A translation can read well and still drop a number or turn "safety" into "security". I built a corpus of
9,511 Turkish–English sentence pairs from journal abstracts, compared translation models on it, and
measured these errors next to the usual quality scores. The result is a small pipeline that checks each
translation and tries again when something is missing.

**[Try the demo on Hugging Face](https://huggingface.co/spaces/sfeyzayildiz/defence-aviation-mt)** (no account
needed; it may take a few minutes to wake up).

<img src="docs/demo.png" width="800" alt="The demo with three Turkish sentences, their translations and what the check found">

*The demo on three invented sentences: the first passes, the second is corrected on the second attempt, and
the third keeps a flag because no candidate had the acronym right. The check does not notice that `YZ` should
be "AI": it accepts acronyms left in Turkish.*

## What I found

1. **Better scores do not mean fewer critical errors.** LoRA raised BLEU by 2.3 to 2.5 points in three
   training runs. On the test articles from 2026 the critical errors did not go down. They did on the
   validation articles, which come from the same years as the training data (11 to 3 or 4).
2. **A simple input fix does reduce them.** NLLB-200 cannot read curly quotes and long dashes, so
   `201–202 rpm` became `201202 rpm`. Replacing them cut the errors on the test set from 36 to 18, with no
   training. On other sentences the effect is smaller (80 to 63).
3. **Quality scores hide a safety problem.** The LoRA model wrote "security" for `emniyet` (safety) in 12
   or 13 of 38 sentences; the model without LoRA did so in 8. The set is small, so this is a lead, not proof
   that LoRA causes it.
4. **Examples in the prompt beat fine-tuning on the test set.** A local 4B LLM with three similar
   training pairs (LaBSE + FAISS) scores 2.3 BLEU higher than the LoRA model, with about the same critical
   errors.
5. **A second attempt fixes about half of the safety errors.** When a rule flags a translation, the model's
   other candidates are checked. This took the LoRA model from 13 to 6. The rule and the count are the
   same, so this is not an independent test.

## Results

878 sentence pairs from 129 articles published in 2026, kept out of the fine-tuning:

| System | BLEU | chrF++ | Term accuracy | Critical errors |
|---|---:|---:|---:|---:|
| OPUS-MT tr-en | 28.28 | 57.01 | 72.9% | 6.3% |
| M2M-100 418M | 30.62 | 60.02 | 79.9% | 3.3% |
| NLLB-200 600M | 37.66 | 64.19 | 85.0% | 4.1% |
| NLLB-200 + input fix | 37.64 | 64.30 | 84.9% | 2.1% |
| NLLB-200 + input fix + LoRA | 40.06 | 66.36 | 87.9% | 2.5% |
| TranslateGemma 4B | 37.74 | 66.20 | 90.5% | 2.1% |
| TranslateGemma 4B + 3 similar examples | **42.38** | **68.72** | **91.5%** | **1.9%** |

A critical error is a number, percentage, unit or acronym that the human translation keeps and the output
loses. A rule-based detector counts them. It finds an estimated 44% of the real errors (95% CI 31–66%, from
AI-assisted labels), so the real rates are probably higher. The differences between 1.9% and 2.5% are too
small to rank those systems.

**[All results, tests and intervals](docs/results.md)** · [Retrieval experiment](docs/retrieval.md) ·
[Input fix on other data](docs/punctuation_check.md) · [Data report](docs/data_report.md)

## How it works

```mermaid
flowchart LR
    A[DergiPark<br>OAI-PMH] --> B[Clean<br>DuckDB, Parquet]
    B --> C[Align sentences<br>LaBSE]
    C --> D[Train and compare<br>LoRA, RAG]
    D --> E[Evaluate<br>quality, critical errors]
```

```mermaid
flowchart LR
    S[Turkish sentence] --> F[Input fix] --> T[Translate] --> G{Check}
    G -- no flag --> O[Translation]
    G -- flagged --> R[Best of 12 candidates] --> O
```

## Try it

To run the demo on your own computer you need Python 3.10 or newer. It downloads NLLB-200 (about 2.5 GB) and runs on a CPU.

```bash
git clone https://github.com/sfeyzayildiz/defence-aviation-mt.git
cd defence-aviation-mt
pip install -e '.[models,demo]'
python -m defence_mt.demo
```

The check also works alone, for translations from any system:

```console
$ python -m defence_mt.gate --source "Uçuş emniyeti %15 arttı." --translation "Flight security increased."
percent: percent "15" is not in the translation
term: "emniyeti" means safety, the translation says security
```

No flag does not mean that the translation is correct.

<details>
<summary>Tests, corpus and score tables</summary>

```bash
pip install -e '.[dev,models,rag]'
pytest                       # tests that need the corpus or model weights are skipped
scripts/rebuild_corpus.sh    # harvest DergiPark again and compare with the published ids
```

From my original harvest files the rebuild gives all 9,511 pairs back unchanged. DergiPark changes over
time, so a new harvest will not match completely.
`scripts/reproduce_results.sh` computes the score tables from the saved model outputs; the seed table comes
from `python -m defence_mt.seeds score`. The outputs contain translations of the abstracts, so they are not
published. On a Mac, PyTorch and FAISS can crash when both are loaded in one process; `OMP_NUM_THREADS=1`
avoids this.

</details>

<details>
<summary>What is in each file</summary>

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

</details>

## Data

| Step | Count |
|---|---:|
| Harvested records | 6,420 |
| Records in the 27 selected journals | 2,853 |
| Valid articles with both abstracts | 1,615 |
| Aligned sentence pairs | 9,511 |
| Train / validation / test pairs | 7,611 / 1,022 / 878 |

Splits are made by article, and the test set holds only 2026 articles.

**The corpus is not included.** 16 of the 27 journals show no licence on their page, and the other 11 show a
CC BY-NC type licence. A script read these; I have not checked them by hand. The repository has the
harvesting code and the id, split and hash of every pair
([`corpus_ids_v1.csv`](benchmarks/corpus_ids_v1.csv)), not the text.

## Limitations

- **Noise in the data:** in a sample of 60 hand-labelled pairs, 8 of the 49 accepted pairs were wrong. This
  also affects the test references.
- **The detector** covers only numbers, percentages, units and acronyms. Its labels are AI-assisted, not an
  independent human check.
- **The safety set is small,** and I noticed the problem on some of its sentences.
- **The input fix was found on the test set.** A test written down in advance then passed on 828 training
  sentences (p = 0.021).
- **TranslateGemma** is larger than NLLB-200 and may have seen some of the abstracts.

The full list is in the [detailed results](docs/results.md#limitations).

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

## Licences and credits

The code is under the [MIT licence](LICENSE). This does not cover the journal abstracts or the models.

NLLB-200 is CC BY-NC 4.0, so the fine-tuned model is for non-commercial research only. The weights
are not published here. OPUS-MT, COMET and LaBSE are under Apache 2.0, M2M-100 and multilingual-e5
under MIT. TranslateGemma is under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), which
include a prohibited use policy. No model is redistributed here.

By Feyza Yıldız. This started as my term project for BİL482 at İstanbul Medeniyet University. The
safety/security set, the translation gate, the retrieval experiment and the checks on other data were
added after the course version. AI coding tools were used during development.
