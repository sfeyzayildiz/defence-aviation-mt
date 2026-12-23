"""Does the LoRA result depend on the training seed?

M4norm was trained once, with seed 42. `train` repeats that training with other seeds and
translates the test and validation sentences with the settings of the notebook; everything else
(data, base weights, steps, beam size, length limits) stays the same. The seed changes the LoRA
initialisation, the dropout and the order of the training pairs.

`score` puts plain NLLB with the punctuation fix (M2norm), the first run (seed 42) and the new runs
next to each other. Three runs are too few for a useful standard deviation, so the table shows
every run.

Usage (train needs a GPU; one seed took 11 minutes of training on a T4):
  python -m defence_mt.seeds train --data <gold> --out <folder> [--seeds 43 44]
  python -m defence_mt.seeds score --data <gold> --out <folder> --results <notebook outputs>
"""

import argparse
import copy
from pathlib import Path

import pandas as pd

from defence_mt.evaluate import corpus_scores, critical_check, load_config
from defence_mt.punctuation import normalise_text
from defence_mt.safety_set import SET_PATH, outcome

NEW_SEEDS = (43, 44)


def with_seed(config, seed):
    config = copy.deepcopy(config)
    config['lora']['seed'] = seed
    return config


def held_out(data_dir):
    """Test and validation pairs, the only ones on which a fine-tuned model is scored."""
    data_dir = Path(data_dir)
    pairs = pd.read_parquet(data_dir / 'sentence_pairs.parquet')
    test = pd.read_parquet(data_dir / 'benchmark_test_v1.parquet').assign(split='test')
    columns = ['pair_id', 'article_id', 'split', 'tr', 'en']
    rows = pd.concat([test[columns], pairs.loc[pairs.split == 'validation', columns]])
    return rows.astype({'pair_id': str, 'article_id': str}).reset_index(drop=True)


def train(data_dir, out, seeds, config):
    from defence_mt import lora
    from defence_mt.safety_set import MODELS, translate_seq2seq

    mapping = config['punctuation']['map']
    data = lora.training_data(data_dir, config, punctuation=mapping)
    rows = held_out(data_dir)
    sources = [normalise_text(t, mapping) for t in rows.tr]
    for seed in seeds:
        folder = Path(out) / f'seed_{seed}'
        lora.train(data_dir, folder, with_seed(config, seed), data=data, model_key='M4norm')
        spec = {**MODELS['M2'], 'adapter': folder / 'adapter'}
        hyps = translate_seq2seq(sources, spec, batch_size=32, device='cuda')
        table = pd.DataFrame({'pair_id': rows.pair_id, 'hyp': hyps})
        table.to_parquet(folder / 'outputs.parquet', index=False)
        print(f'seed {seed}: {len(table)} translations in {folder}', flush=True)


def score(rows, contrast, outputs, config):
    """One row per run. outputs maps a run to a pair_id -> text series."""
    unseen = contrast[contrast.split != 'train']
    table = []
    for run, hyp in outputs.items():
        row = {'run': run}
        for split in ('test', 'validation'):
            part = rows[rows.split == split].reset_index(drop=True)
            texts = hyp.loc[part.pair_id].fillna('').tolist()
            flags = critical_check(part, {run: texts}, config['evaluate']['critical'])[run]
            scores = corpus_scores(texts, part.en)
            row |= {
                f'{split}_BLEU': scores['BLEU']['score'],
                f'{split}_chrF2++': scores['chrF2++']['score'],
                f'{split}_errors': int(flags.critical_error.sum()),
                f'{split}_errors_confirmed': int(flags.critical_error_confirmed.sum()),
            }
        for group, part in unseen.groupby('group'):
            results = [outcome(group, t) for t in hyp.loc[part.pair_id].fillna('')]
            row[f'{group}_confused'] = results.count('confused')
        table.append(row)
    return pd.DataFrame(table)


def load_outputs(out, results):
    """M2norm and seed 42 from the notebook outputs, the other seeds from `out`."""
    from defence_mt.rag import load_nllb

    first = load_nllb(results)
    outputs = {'M2norm (no LoRA)': first['M2norm'], 'seed 42': first['M4norm']}
    for path in sorted(Path(out).glob('seed_*/outputs.parquet')):
        table = pd.read_parquet(path).astype({'pair_id': str})
        outputs[path.parent.name.replace('_', ' ')] = table.set_index('pair_id').hyp
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['train', 'score'])
    parser.add_argument('--data', type=Path, required=True, help='folder with the gold tables')
    parser.add_argument('--out', type=Path, required=True, help='one subfolder per seed')
    parser.add_argument('--seeds', type=int, nargs='+', default=NEW_SEEDS)
    parser.add_argument('--results', type=Path, help='notebook outputs (predictions/, validation/)')
    parser.add_argument('--report', type=Path, help='write lora_seeds.csv to this folder')
    args = parser.parse_args(argv)
    config = load_config()
    if args.step == 'train':
        train(args.data, args.out, args.seeds, config)
        return
    if not args.results:
        parser.error('score needs --results')
    contrast = pd.read_csv(SET_PATH, dtype={'pair_id': str, 'article_id': str})
    table = score(held_out(args.data), contrast, load_outputs(args.out, args.results), config)
    print(table.to_string(index=False))
    if args.report:
        table.to_csv(args.report / 'lora_seeds.csv', index=False)


if __name__ == '__main__':
    main()
