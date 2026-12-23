# Does the punctuation fix hold outside the test set?

I found the punctuation problem on test outputs, so the test result is exploratory. This page
checks the same comparison, NLLB with and without the fix (M2 against M2norm), on other data.

## Protocol

Written before the training pairs were translated. The validation scores were already known.

- **Data:** training pairs. M2 is the published NLLB-200 model and was never trained on this corpus,
  so these pairs are new to it. The character map was chosen on training and validation text, by
  looking at which characters the tokenizer cannot read, not at any translation.
- **Sentences:** only those whose source the map changes and that have a number, percentage, unit or
  acronym kept by the reference. In all others the two systems get the same input or cannot make a
  confirmed error.
- **Primary test:** confirmed critical errors, two-sided exact McNemar, p < 0.05.
- **Also reported:** the interval from resampling whole articles, and the result split by whether the
  source has a long dash (– or —).
- **Settings:** same weights, beam size and length limits as in the main experiment, on a CPU in
  32-bit precision.
