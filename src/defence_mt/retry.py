"""Second attempt for translations that the gate flags.

The first translation is kept when the gate (gate.py) has nothing to say. Otherwise the model is
asked for its `CANDIDATES` best beams and the one with the fewest flags is used; between equals the
more likely one wins, and the first translation is kept unless a candidate is strictly better. No
word is forced into the sentence and nothing is edited by hand.

The gate and the critical error score share their rules, so a lower error rate after the retry is
partly built in. What the numbers show is how often the model already had a better answer among its
beams; whether the new sentence is a better translation has to be read by a person.

Usage (test and validation sentences only):
  python -m defence_mt.retry run --data <gold> --adapter <lora_norm>/adapter \\
      --first <outputs>/predictions/M4norm.parquet <outputs>/validation/M4norm.parquet \\
      --out data/retry/M4norm.parquet
  python -m defence_mt.retry score --data <gold> --out data/retry
"""

import argparse
from pathlib import Path

import pandas as pd

from defence_mt.evaluate import load_config
from defence_mt.gate import load_settings, prepare, review
from defence_mt.safety_set import SET_PATH

BEAMS = 12
CANDIDATES = 12


def choose(source, first, candidates, settings):
    """The candidate with the fewest gate flags, or `first` if none has fewer."""
    best, fewest = first, len(review(source, first, settings).flags)
    for candidate in candidates:
        flags = len(review(source, candidate, settings).flags)
        if flags < fewest:
            best, fewest = candidate, flags
    return best


def retry(sources, first, translate, settings):
    """first with a second attempt for the flagged sentences.

    translate maps prepared sources to a list of candidates each. Returns a table with the final
    text and the number of flags before and after."""
    before = [len(review(s, t, settings).flags) for s, t in zip(sources, first, strict=True)]
    flagged = [i for i, n in enumerate(before) if n]
    final = list(first)
    if flagged:
        found = translate([prepare(sources[i], settings) for i in flagged])
        for i, candidates in zip(flagged, found, strict=True):
            final[i] = choose(sources[i], first[i], candidates, settings)
    after = [len(review(s, t, settings).flags) for s, t in zip(sources, final, strict=True)]
    return pd.DataFrame(
        {'first': first, 'hyp': final, 'flags_before': before, 'flags_after': after}
    )


def nllb_candidates(adapter=None, device='cpu', ctranslate2=None):
    """ctranslate2: folder with the converted model (LoRA already merged), used instead."""
    from defence_mt.safety_set import MODELS, translate_ctranslate2, translate_seq2seq

    if ctranslate2:
        return lambda texts: translate_ctranslate2(
            texts, MODELS['M2'], ctranslate2, beams=BEAMS, candidates=CANDIDATES
        )
    spec = {**MODELS['M2'], 'adapter': adapter}
    return lambda texts: translate_seq2seq(
        texts, spec, batch_size=4, device=device, beams=BEAMS, candidates=CANDIDATES
    )


def score_runs(rows, contrast, tables, config):
    """First and final text of every system: quality and errors on the test and validation
    sentences, and safety/security confusions outside the training data (seeds.score)."""
    from defence_mt.seeds import score

    outputs = {}
    for system, table in tables.items():
        table = table.set_index('pair_id')
        outputs[f'{system}, first'] = table['first']
        outputs[f'{system}, retry'] = table.hyp
    return score(rows, contrast, outputs, config)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['run', 'score'])
    parser.add_argument('--data', type=Path, required=True, help='folder with the gold tables')
    parser.add_argument('--first', type=Path, nargs='+', help='tables with pair_id and hyp')
    parser.add_argument('--adapter', type=Path, help='LoRA adapter folder; without it plain NLLB')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--ctranslate2', type=Path, help='converted model, faster on a CPU')
    parser.add_argument('--out', type=Path, required=True, help='run: file, score: its folder')
    parser.add_argument('--report', type=Path, help='write retry.csv to this folder')
    args = parser.parse_args(argv)

    from defence_mt.seeds import held_out

    rows = held_out(args.data)
    if args.step == 'score':
        contrast = pd.read_csv(SET_PATH, dtype={'pair_id': str, 'article_id': str})
        tables = {p.stem: pd.read_parquet(p) for p in sorted(args.out.glob('*.parquet'))}
        table = score_runs(rows, contrast, tables, load_config())
        print(table.to_string(index=False))
        if args.report:
            table.to_csv(args.report / 'retry.csv', index=False)
        return
    if not args.first:
        parser.error('run needs --first')
    pairs = rows.set_index('pair_id')
    first = pd.concat([pd.read_parquet(p) for p in args.first]).astype({'pair_id': str})
    first = first[first.pair_id.isin(pairs.index)].reset_index(drop=True)
    table = retry(
        pairs.tr.loc[first.pair_id].tolist(),
        first.hyp.fillna('').tolist(),
        nllb_candidates(args.adapter, args.device, args.ctranslate2),
        load_settings(),
    )
    table.insert(0, 'pair_id', first.pair_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)
    changed = table['first'] != table.hyp
    print(
        f'{(table.flags_before > 0).sum()} of {len(table)} flagged, {changed.sum()} replaced, '
        f'{(table.flags_after > 0).sum()} still flagged'
    )


if __name__ == '__main__':
    main()
