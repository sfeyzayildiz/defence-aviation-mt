# Where the README numbers come from

Every number in the [README](../README.md), with the file it can be checked in and the command that writes
that file. "Not traceable" means that no results file in this repository has the number.

- The commands are read from the code that writes each file. They were not run again for this page.
- Most commands need the corpus and the saved model outputs, which are not published. The files in the third
  column are.
- README values are rounded. "Derived" marks a value that needs a small calculation from the file.
- "Critical errors" in the README are the confirmed ones. Its chrF++ is the column `chrF++` or `chrF2++`.
- Version numbers, licence names and the years of cited papers are left out.

## What I found

| Claim | Value in README | Source file and row/column | Command |
|---|---|---|---|
| Corpus size (introduction) | 9,511 pairs | [`data_report.md`](data_report.md), "Sentence pairs kept"; also the number of rows in [`corpus_ids_v1.csv`](../benchmarks/corpus_ids_v1.csv) | `data_report`; `corpus_ids write` |
| Sentences in the demo picture | three | not traceable (the picture is a screenshot; the sentences are `EXAMPLES` in `src/defence_mt/demo.py`) | – |
| BLEU gain from LoRA, three runs | 2.3 to 2.5 | [`lora_seeds.csv`](results/lora_seeds.csv), `test_BLEU`, rows `seed 42`, `seed 43`, `seed 44` minus `M2norm (no LoRA)`. Derived: 2.42, 2.46, 2.30 | `seeds score` |
| Validation errors without and with LoRA | 11 to 3 or 4 | [`lora_seeds.csv`](results/lora_seeds.csv), `validation_errors_confirmed`: 11; 3, 3, 4 | `seeds score` |
| Example of lost punctuation | `201–202 rpm` → `201202 rpm` | not traceable (a model output; also quoted in [`results.md`](results.md), but not in a results file) | – |
| Input fix, errors on the test set | 36 to 18 | [`punctuation_check.csv`](results/punctuation_check.csv), row `test, M2, M2norm, confirmed`, `errors_baseline` and `errors_system` | `punctuation_check score` |
| Input fix, errors on other sentences | 80 to 63 | [`punctuation_check.csv`](results/punctuation_check.csv), row `training, affected, M2, M2norm, confirmed`, same columns | `punctuation_check score` |
| `emniyet` written as "security", with LoRA | 12 or 13 | [`lora_seeds.csv`](results/lora_seeds.csv), `emniyet_confused`, rows `seed 42`, `seed 43`, `seed 44`: 13, 12, 12 | `seeds score` |
| The same without LoRA | 8 | [`lora_seeds.csv`](results/lora_seeds.csv), `emniyet_confused`, row `M2norm (no LoRA)` | `seeds score` |
| `emniyet` sentences in that count | 38 | [`safety_security_v1.csv`](../benchmarks/safety_security_v1.csv), rows with `group` = `emniyet` and `split` = `validation` or `test`. Derived: 16 + 22 | `safety_set build` |
| Size of the local LLM | 4B | not traceable (a setting: `--model translategemma:4b` in `src/defence_mt/rag.py`) | – |
| Examples in the prompt | three | not traceable (a setting: `--k 3` in `src/defence_mt/rag.py`) | – |
| LLM with examples against LoRA | 2.3 BLEU higher | [`rag_system_tests.csv`](results/rag_system_tests.csv), row `M4norm, rag, BLEU`, `change` | `rag score` |
| Second attempt, safety errors of the LoRA model | 13 to 6 ("about half") | [`retry.csv`](results/retry.csv), `emniyet_confused`, rows `M4norm, first` and `M4norm, retry` | `retry score` |

## Results

| Claim | Value in README | Source file and row/column | Command |
|---|---|---|---|
| Test set | 878 pairs, 129 articles, 2026 | [`benchmark_test_v1.json`](../benchmarks/benchmark_test_v1.json), `pairs`, `articles`, `selection.test_years` | `align freeze` |
| OPUS-MT tr-en | 28.28, 57.01, 72.9%, 6.3% | [`model_scores.csv`](results/model_scores.csv), row `M1`: `BLEU`, `chrF++`, `term_acc_all`, `critical_error_rate_confirmed` | `evaluate run`, `report readme` |
| M2M-100 418M | 30.62, 60.02, 79.9%, 3.3% | [`model_scores.csv`](results/model_scores.csv), row `M3`, same columns | `evaluate run`, `report readme` |
| NLLB-200 600M | 37.66, 64.19, 85.0%, 4.1% | [`model_scores.csv`](results/model_scores.csv), row `M2`, same columns | `evaluate run`, `report readme` |
| NLLB-200 + input fix | 37.64, 64.30, 84.9%, 2.1% | [`model_scores.csv`](results/model_scores.csv), row `M2norm`, same columns. The rate is 18 of 878 = 2.050%, stored as 0.0205 | `evaluate run`, `report readme` |
| NLLB-200 + input fix + LoRA | 40.06, 66.36, 87.9%, 2.5% | [`model_scores.csv`](results/model_scores.csv), row `M4norm`, same columns | `evaluate run`, `report readme` |
| TranslateGemma 4B | 37.74, 66.20, 90.5%, 2.1% | [`rag_scores.csv`](results/rag_scores.csv), row `plain`: `BLEU`, `chrF2++`, `term_accuracy`, `critical_errors_confirmed`. The rate is 18 of 878 (`confirmed_count`) | `rag score` |
| TranslateGemma 4B + 3 similar examples | 42.38, 68.72, 91.5%, 1.9% | [`rag_scores.csv`](results/rag_scores.csv), row `rag`, same columns | `rag score` |
| Real errors the detector finds | 44% (95% CI 31–66%) | [`detector_audit.csv`](results/detector_audit.csv), row `all`: `recall`, `recall_low`, `recall_high` | `audit score` |
| Rates too close to rank | 1.9% and 2.5% | the two rates above; test in [`rag_system_tests.csv`](results/rag_system_tests.csv), row `M4norm, rag, critical_error_rate_confirmed` (`p_value` 0.4731) | `rag score` |

## How it works and Try it

| Claim | Value in README | Source file and row/column | Command |
|---|---|---|---|
| Candidates for a flagged translation (text of the picture) | 12 | not traceable (a setting: `CANDIDATES` in `src/defence_mt/retry.py`, `candidates` in `demo.py`) | – |
| Download size of NLLB-200 | about 2.5 GB | [model files on Hugging Face](https://huggingface.co/facebook/nllb-200-distilled-600M/tree/f8d333a098d19b4fd9a8b18f94170487ad3f821d), at the revision the code uses. Derived: `pytorch_model.bin` has 2,460,457,927 bytes; with the config and tokenizer files it is 2.48 GB | – (published by Meta) |
| Possible download on the first run | about 5 GB | the files above and [`model.safetensors` on Hugging Face](https://huggingface.co/facebook/nllb-200-distilled-600M/tree/a3e77be725cf30383f1faeb8d2f0b0ea98ac554e) (pull request 45 of the model page). Derived: 2.48 GB + 2,460,355,912 bytes (2.46 GB) = 4.94 GB | – (transformers fetches both) |
| Example of the check | `%15`, `percent "15"` | not traceable to a file; the command in the README prints it and needs no model or data | `gate`, as shown in the README |
| Pairs that a rebuild gives back unchanged | all 9,511 | not traceable yet: the earlier result was only printed. The next rebuild will save it in `docs/results/rebuild_check.csv` (`same`, `matches`). The total is in [`corpus_ids_v1.csv`](../benchmarks/corpus_ids_v1.csv) | `scripts/rebuild_corpus.sh FILE...` with the original harvest files (runs `corpus_ids verify`) |

## Data

| Claim | Value in README | Source file and row/column | Command |
|---|---|---|---|
| Harvested records | 6,420 | [`data_report.md`](data_report.md#from-records-to-sentence-pairs), "Harvested records" | `data_report` |
| Records in the 27 selected journals | 2,853 | [`data_report.md`](data_report.md#from-records-to-sentence-pairs), "Records in the selected journals"; 27 is in the [licence section](data_report.md#licences) | `data_report` |
| Valid articles with both abstracts | 1,615 | [`data_report.md`](data_report.md#from-records-to-sentence-pairs), "Valid articles" | `data_report` |
| Aligned sentence pairs | 9,511 | [`data_report.md`](data_report.md#from-records-to-sentence-pairs), "Sentence pairs kept" | `data_report` |
| Train / validation / test pairs | 7,611 / 1,022 / 878 | [`data_report.md`](data_report.md#splits), row `all` | `data_report` |
| Year of the test articles | 2026 | [`benchmark_test_v1.json`](../benchmarks/benchmark_test_v1.json), `selection.test_years` | `align freeze` |
| Journals without a licence, and with a CC BY-NC type | 16 of 27, 11 | [`data_report.md`](data_report.md#licences), licence table. Derived: 11 = 5 + 2 + 4 | `data_report` |

## Limitations

| Claim | Value in README | Source file and row/column | Command |
|---|---|---|---|
| Hand-labelled pairs | 60 | [`data_report.md`](data_report.md#alignment-quality), first sentence | `thresholds alignment`, `data_report` |
| Wrong pairs among the accepted ones | 8 of 49 | [`data_report.md`](data_report.md#alignment-quality). Derived: 8 wrong and 41 correct pairs kept | `thresholds alignment`, `data_report` |
| Input fix on training sentences | 828 sentences, p = 0.021 | [`punctuation_check.csv`](results/punctuation_check.csv), row `training, affected, M2, M2norm, confirmed`: `pairs`, `p_mcnemar` | `punctuation_check score` |
| LoRA on the validation set (in [`results.md`](results.md), not in the README) | p = 0.021 | [`punctuation_check.csv`](results/punctuation_check.csv), row `validation, M2norm, M4norm, confirmed`. Derived from `fixed` (9) and `new` (1): the exact McNemar p is 0.021484. `p_mcnemar` stores the rounded 0.0215 | `punctuation_check score` |

## Commands in full

Capital letters are folders: `GOLD` has the corpus tables, `OUTPUTS` the notebook outputs, and `RAG`, `CHECK`,
`RETRY`, `AUDIT` and `SEEDS` the outputs of the module with that name (`CHECK` is `punctuation_check`).
[`scripts/reproduce_results.sh`](../scripts/reproduce_results.sh) runs the ones marked with \*.

| Short name | Command |
|---|---|
| `evaluate run` \* | `python -m defence_mt.evaluate run --data GOLD --results OUTPUTS --out WORK/eval` |
| `report readme` \* | `python -m defence_mt.report readme --results WORK --docs WORK/docs`, then copy `WORK/docs/results/*.csv` to `docs/results/` |
| `rag score` \* | `python -m defence_mt.rag score --gold GOLD --work RAG --nllb OUTPUTS --report docs/results` |
| `punctuation_check score` \* | `python -m defence_mt.punctuation_check score --pairs GOLD/sentence_pairs.parquet --outputs OUTPUTS --work CHECK --report docs/results` |
| `retry score` \* | `python -m defence_mt.retry score --data GOLD --out RETRY --report docs/results` |
| `audit score` \* | `python -m defence_mt.audit score --folder AUDIT --report docs/results` |
| `seeds score` | `python -m defence_mt.seeds score --data GOLD --out SEEDS --results OUTPUTS --report docs/results` |
| `thresholds alignment` | `python -m defence_mt.thresholds alignment` (writes `alignment_threshold.json`, which `data_report` reads; not published) |
| `data_report` | `python -m defence_mt.data_report` |
| `align freeze` | `python -m defence_mt.align freeze` |
| `corpus_ids write` | `python -m defence_mt.corpus_ids write --pairs GOLD/sentence_pairs.parquet` |
| `safety_set build` | `python -m defence_mt.safety_set build --pairs GOLD/sentence_pairs.parquet` |
