# Data report

Written by `python -m defence_mt.data_report` from the silver and gold tables. Counts only: the
corpus text is not published (see [Licences](#licences)).

## From records to sentence pairs

| Step | Count |
|---|---:|
| Harvested records | 6,420 |
| Records in the selected journals | 2,853 |
| Records with a Turkish and an English abstract | 1,621 |
| Valid articles | 1,615 |
| Articles with at least one aligned pair | 1,583 |
| Candidate sentence pairs | 11,759 |
| Sentence pairs kept | 9,511 |

The median sentence has 19 words in Turkish and 24 in English.

## Where records are lost

1,238 of 2,853 records are not usable. Most have no abstract in one of the two languages. The loss
is uneven: `jav` keeps 69 of 379 records, so the corpus says less about this journal than its size
suggests. I did not check whether the missing abstracts exist on the article pages; only the OAI-PMH
records were read.

A record can have more than one problem.

| Journal | Sub-domain | Records | Valid | No Turkish abstract | No English abstract | Same text in both languages | Pairs | Licence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| gbd | defence_security | 256 | 230 | 2 | 23 | 6 | 1,283 | CC BY-NC 4.0 |
| guvenlikstrtj | defence_security | 384 | 249 | 6 | 129 | 114 | 1,255 | none shown |
| khosbd | defence_security | 386 | 162 | 48 | 222 | 2 | 969 | none shown |
| savsad | defence_security | 109 | 108 | 0 | 1 | 1 | 756 | CC BY-NC-SA 4.0 |
| tiha | aviation | 80 | 70 | 1 | 8 | 1 | 539 | none shown |
| jar | aviation | 86 | 78 | 1 | 7 | 0 | 538 | CC BY-NC 4.0 |
| jnse | defence_security | 309 | 110 | 145 | 121 | 0 | 535 | CC BY-NC-SA 4.0 |
| gcd | defence_security | 132 | 87 | 9 | 36 | 1 | 474 | none shown |
| jav | aviation | 379 | 69 | 303 | 7 | 12 | 392 | CC BY-NC 4.0 |
| jass | aviation | 65 | 47 | 2 | 16 | 0 | 384 | CC BY-NC-SA 4.0 |
| khobilim | defence_security | 104 | 87 | 4 | 14 | 0 | 368 | CC BY-NC-SA 4.0 |
| ijaa | aviation | 51 | 39 | 12 | 0 | 5 | 297 | CC BY-NC 4.0 |
| htde | military_history | 78 | 54 | 1 | 22 | 1 | 277 | none shown |
| traddergi | defence_security | 59 | 33 | 8 | 17 | 5 | 200 | none shown |
| jasam | aviation | 30 | 29 | 1 | 0 | 1 | 192 | CC BY-NC-ND 4.0 |
| saga | defence_security | 32 | 26 | 0 | 6 | 0 | 178 | none shown |
| hfaa | aviation | 27 | 24 | 1 | 2 | 2 | 161 | none shown |
| suhad | aviation | 29 | 28 | 1 | 1 | 0 | 150 | none shown |
| jsis | defence_security | 25 | 22 | 0 | 2 | 0 | 141 | none shown |
| icad | defence_security | 40 | 17 | 4 | 19 | 2 | 118 | none shown |
| stramarine | defence_security | 27 | 16 | 2 | 9 | 1 | 117 | none shown |
| sjsmse | aviation | 27 | 13 | 14 | 0 | 0 | 106 | none shown |
| saarj | aviation | 10 | 10 | 0 | 0 | 0 | 47 | none shown |
| adenj | aviation | 7 | 7 | 0 | 0 | 0 | 34 | CC BY-NC-ND 4.0 |
| ijast | aviation | 66 | 0 | 66 | 0 | 0 | 0 | none shown |
| ram | aviation | 44 | 0 | 44 | 0 | 0 | 0 | CC BY-NC 4.0 |
| jcivilavia | aviation | 11 | 0 | 7 | 4 | 0 | 0 | none shown |

## Splits

Sentence pairs per sub-domain. Splits are made by article. The test set holds only articles
published in 2026, and it was frozen before any model was run.

| Sub-domain | train | validation | test |
|---|---:|---:|---:|
| aviation | 2,168 | 271 | 401 |
| defence_security | 5,215 | 727 | 452 |
| military_history | 228 | 24 | 25 |
| all | 7,611 | 1,022 | 878 |

## Alignment quality

Checked on 60 randomly drawn candidate pairs that I labelled without seeing the score: 41 correct
pairs kept, 8 wrong pairs kept, 3 correct pairs dropped, 8 wrong pairs dropped. Precision is 0.84
(95% CI 0.73 to 0.93) and recall 0.93 (0.84 to 1.00).

So roughly one kept pair in 6 may be wrong, also in the test set. The sample is small and the
interval is wide.

## The references are not consistent

This limits what any score on this corpus can mean.

**Safety and security.** In Turkish aviation terms `emniyet` is safety and `güvenlik` is security.
The table counts the words in the human translation of aviation sentences that have only one of the
two. `güvenlik` becomes "safety" in 38 of 97 sentences. The counts do not show whether the author or
the translator used the word loosely.

| Source word | Sentences | safety | security | both | neither |
|---|---:|---:|---:|---:|---:|
| emniyet | 127 | 120 | 1 | 2 | 4 |
| güvenlik | 97 | 38 | 50 | 5 | 4 |

**Türkiye or Turkey.** Sentences with "Türkiye" in the source, by year of publication. The
references moved to the new spelling after 2021, so a model trained on older text is marked down for
writing "Turkey".

| Year | Sentences | Türkiye | Turkey |
|---|---:|---:|---:|
| 2010 | 1 | 0 | 1 |
| 2012 | 2 | 0 | 1 |
| 2013 | 1 | 0 | 0 |
| 2014 | 3 | 0 | 3 |
| 2015 | 2 | 0 | 2 |
| 2016 | 15 | 0 | 13 |
| 2017 | 13 | 0 | 10 |
| 2018 | 26 | 0 | 24 |
| 2019 | 34 | 0 | 32 |
| 2020 | 40 | 0 | 37 |
| 2021 | 40 | 0 | 40 |
| 2022 | 52 | 10 | 39 |
| 2023 | 52 | 36 | 13 |
| 2024 | 95 | 49 | 44 |
| 2025 | 107 | 63 | 36 |
| 2026 | 62 | 36 | 8 |

## Licences

| Licence | Journals | Pairs | Share |
|---|---:|---:|---:|
| CC BY-NC 4.0 | 5 | 2,510 | 26.4% |
| CC BY-NC-ND 4.0 | 2 | 226 | 2.4% |
| CC BY-NC-SA 4.0 | 4 | 2,043 | 21.5% |
| none shown | 16 | 4,732 | 49.8% |

16 of 27 journals show no licence on their DergiPark page. 14 of them contribute 4,732 pairs. The
other 11 have CC BY-NC type licences, some of which do not allow derivatives. This is why the
repository has the code, the ids and the checksums, but not the text. The licences were read from
the journal pages by a script; 0 of 27 were checked by hand.

## Known problems

- **One annotator.** One person labelled the alignment sample. There is no second
  annotator and no agreement score.
- **Journals were chosen by hand** from the harvested list, so the corpus is not a random sample of
  Turkish defence and aviation writing.
- **Abstracts only.** Manuals, reports and spoken language are not covered.
- **Direction is unknown.** The records do not say which abstract was written first, or whether the
  English one was itself machine translated.
