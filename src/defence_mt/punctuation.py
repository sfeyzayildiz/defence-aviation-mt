"""Punctuation normalisation for the NLLB ablation (M2norm, M4norm) and its checks.

The NLLB-200 SentencePiece vocabulary has no ’ ‘ “ ” „ « » – —: each becomes <unk>, and
decoding with skip_special_tokens drops it ('Turkey’s' -> 'Turkeys', '2015–2025' -> '20152025').
On the source side the base model already glues digit ranges; on the target side M4 learnt to
produce <unk> because 843 of its 8,525 training targets contain one.

config `punctuation.map` replaces these characters with forms the vocabulary has. It was chosen
on the LoRA training data only. It is applied to:
  - M4norm training data (train + validation, both sides), see lora.training_data;
  - the source sentences of M2norm and M4norm at translation time (notebook §7);
  - copies of hypotheses and references in the robustness table (evaluate.run_all).
The frozen test file and its references are never changed.
"""

import re
from collections import Counter

import pandas as pd

POSSESSIVE = re.compile(r"[’'ʼ]s\b")
TURKEYS = re.compile(r'\bTurkeys\b')
DIGIT_RANGE = re.compile(r'(\d+)\s?[–—]\s?(\d+)')


class UnknownTokenError(ValueError):
    """Text still contains characters that the tokenizer turns into <unk>."""


def normalise_text(text, mapping):
    return text.translate(str.maketrans(mapping))


def normalise_frame(frame, mapping, columns=('tr', 'en')):
    """Copy of frame with columns normalised, and how many rows changed in each column."""
    frame = frame.copy()
    changed = {}
    for column in columns:
        normalised = frame[column].map(lambda t: normalise_text(t, mapping))
        changed[column] = int((normalised != frame[column]).sum())
        frame[column] = normalised
    return frame, changed


# ---------------------------------------------------------------- <unk> check


def _is_unknown(tokenizer, character, cache):
    if character not in cache:
        ids = tokenizer(character, add_special_tokens=False)['input_ids']
        cache[character] = tokenizer.unk_token_id in ids
    return cache[character]


def unknown_characters(tokenizer, texts, cache=None):
    """Rows with at least one <unk> character, and every such character with its count.

    Characters are checked one at a time; SentencePiece maps a character outside its
    vocabulary to <unk> wherever it stands, so this equals encoding the whole text."""
    cache = {} if cache is None else cache
    texts = list(texts)
    counts = Counter(c for t in texts for c in t)
    unknown = {c for c in counts if _is_unknown(tokenizer, c, cache)}
    rows = sum(any(c in unknown for c in t) for t in texts)
    return {
        'rows': rows,
        'texts': len(texts),
        'characters': {
            f'U+{ord(c):04X} {c}': counts[c] for c in sorted(unknown, key=lambda c: (-counts[c], c))
        },
    }


def unknown_report(tokenizer, frames, columns=('tr', 'en')):
    """unknown_characters for every frame (e.g. train, validation) and column."""
    cache = {}
    return {
        name: {c: unknown_characters(tokenizer, frame[c], cache) for c in columns}
        for name, frame in frames.items()
    }


def assert_no_unknown(report):
    """Stop, listing the remaining characters and their counts, if any text has <unk>."""
    problems = [
        f'{name} {column}: {entry["rows"]} of {entry["texts"]} rows; characters: '
        + ', '.join(f'{c} x{n}' for c, n in entry['characters'].items())
        for name, columns in report.items()
        for column, entry in columns.items()
        if entry['rows']
    ]
    if problems:
        raise UnknownTokenError(
            'characters still map to <unk> after punctuation normalisation '
            '(extend config punctuation.map):\n' + '\n'.join(problems)
        )


# ---------------------------------------------------------------- output checks


def possessive_retention(references, hypotheses):
    """Of the references with an English possessive 's (’s or 's), how many outputs keep one."""
    with_possessive = kept = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        if POSSESSIVE.search(reference):
            with_possessive += 1
            kept += bool(POSSESSIVE.search(hypothesis))
    return {
        'references_with_possessive': with_possessive,
        'possessive_kept': kept,
        'possessive_rate': round(kept / with_possessive, 4) if with_possessive else None,
    }


def turkeys(hypotheses):
    """'Turkeys': Turkey’s with the apostrophe dropped."""
    return sum(len(TURKEYS.findall(h)) for h in hypotheses)


def glued_ranges(sources, hypotheses):
    """Source digit ranges with an en/em dash, and how many the output writes as one number."""
    ranges = glued = 0
    for source, hypothesis in zip(sources, hypotheses, strict=True):
        for low, high in DIGIT_RANGE.findall(source):
            ranges += 1
            glued += bool(re.search(rf'(?<!\d){low}{high}(?!\d)', hypothesis))
    return {'dash_ranges': ranges, 'dash_ranges_glued': glued}


def output_checks(sources, references, hypotheses):
    return {
        **possessive_retention(references, hypotheses),
        'turkeys': turkeys(hypotheses),
        **glued_ranges(sources, hypotheses),
    }


def output_table(sources, references, outputs):
    """output_checks for every model; outputs maps model key -> hypotheses."""
    return pd.DataFrame(
        [{'model': k, **output_checks(sources, references, v)} for k, v in sorted(outputs.items())]
    )
