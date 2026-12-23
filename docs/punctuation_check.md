# Does the punctuation fix hold outside the test set?

I found the punctuation problem on test outputs, so the test result is exploratory. This page
checks the same comparison, NLLB with and without the fix (M2 against M2norm), on other data.

## Protocol

Written before the training pairs were translated. The validation scores were already known.

- **Data:** training pairs. M2 is the published NLLB-200 model and was not fine-tuned on these pairs.
  Whether they were in its original training data is not known. The character map was chosen on training
  and validation text, by looking at which characters the tokenizer cannot read, not at any translation.
- **Sentences:** only those whose source the map changes and that have a number, percentage, unit or
  acronym kept by the reference. In all others the two systems get the same input or cannot make a
  confirmed error.
- **Primary test:** confirmed critical errors, two-sided exact McNemar, p < 0.05.
- **Also reported:** the interval from resampling whole articles, and the result split by whether the
  source has a long dash (– or —).
- **Settings:** same weights, beam size and length limits as in the main experiment, on a CPU in
  32-bit precision.

Two changes after the protocol:

- PyTorch was too slow on the CPU, so I stopped that run before it wrote any output and used CTranslate2
  with the same weights for both systems. On 97 test sentences it gave the same text as the original GPU
  run in 87 cases, and in 33 of the 37 with a long dash.
- The first version said that the training pairs were new to M2. I cannot know that, so I corrected the
  sentence. The test itself did not change.

## Results

Confirmed critical errors ([all rows](results/punctuation_check.csv)). The interval is for the change in
percentage points, from resampling whole articles.

| Data | Pairs | M2 | M2norm | Fixed | New | p | Change [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Training, affected sentences (primary)** | 828 | 80 | 63 | 33 | 16 | 0.021 | −2.1 [−3.7, −0.5] |
| of these, with a long dash | 26 | 9 | 1 | 8 | 0 | 0.008 | −30.8 [−48.3, −14.8] |
| of these, without | 802 | 71 | 62 | 25 | 16 | 0.21 | −1.1 [−2.6, 0.4] |
| Validation, all sentences | 1,022 | 16 | 11 | 5 | 0 | 0.063 | −0.5 [−1.0, −0.1] |
| Test, all sentences (where I found it) | 878 | 36 | 18 | 19 | 1 | < 0.001 | −2.1 [−3.2, −1.1] |

- **The fix also holds outside the test set.** The primary test passes, so this part is no longer only
  exploratory.
- **The size on the test set does not carry over.** There the errors halved. Among the affected training
  sentences they fell by about a fifth, and only 3 of the 1,022 validation sentences have a long dash,
  against 37 of 878 in the test set.
- **Long dashes are the clear case.** For curly quotes alone the direction is the same, but the result
  is not significant, and the changed input also causes new errors (16).
- The affected sentences were chosen because an error is possible there, so their error rate says
  nothing about the corpus as a whole.
