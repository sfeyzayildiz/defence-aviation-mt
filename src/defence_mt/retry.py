"""Second attempt for translations that the gate flags.

The first translation is kept when the gate (gate.py) has nothing to say. Otherwise the model is
asked for its `CANDIDATES` best beams and the one with the fewest flags is used; between equals the
more likely one wins, and the first translation is kept unless a candidate is strictly better. No
word is forced into the sentence and nothing is edited by hand.

The gate and the critical error score share their rules, so a lower error rate after the retry is
partly built in. What the numbers show is how often the model already had a better answer among its
beams; whether the new sentence is a better translation has to be read by a person.

Usage:
  python -m defence_mt.retry run --pairs <gold>/sentence_pairs.parquet \\
      --first <outputs>/M4norm.parquet --adapter <lora_norm>/adapter --out data/retry/M4norm.parquet
"""

import argparse
from pathlib import Path

import pandas as pd

from defence_mt.gate import load_settings, prepare, review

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


def nllb_candidates(adapter=None, device='cpu'):
    from defence_mt.safety_set import MODELS, translate_seq2seq

    spec = {**MODELS['M2'], 'adapter': adapter}
    return lambda texts: translate_seq2seq(
        texts, spec, batch_size=4, device=device, beams=BEAMS, candidates=CANDIDATES
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['run'])
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--first', type=Path, required=True, help='pair_id, hyp of the first run')
    parser.add_argument('--adapter', type=Path, help='LoRA adapter folder; without it plain NLLB')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    pairs = pd.read_parquet(args.pairs).astype({'pair_id': str}).set_index('pair_id')
    first = pd.read_parquet(args.first).astype({'pair_id': str})
    first = first[first.pair_id.isin(pairs.index)].reset_index(drop=True)
    table = retry(
        pairs.tr.loc[first.pair_id].tolist(),
        first.hyp.fillna('').tolist(),
        nllb_candidates(args.adapter, args.device),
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
