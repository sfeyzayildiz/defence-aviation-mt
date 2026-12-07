"""Critical error breakdown by kind, and the pairs where one model errs and another does not.

Runs locally on CPU from copies of the Drive outputs (predictions/ and runs/), with the same
benchmark, check and settings as evaluate.py. Item level: every number, percentage, unit and
acronym of a source is checked against the reference and each output.

  all        the item is missing from the output
  confirmed  missing from the output but present in the reference

Kind groups: number = number + percent, acronym, other = unit.

An acronym flagged as missing may have been translated into an English acronym that the check
does not know (KÖİ -> PPP). `acronym_rendering` looks for that: an all-capitals token of the
output that is not in the source; `reference_acronym` when the reference has the same token,
`other_acronym` when only the output has it, `not_found` otherwise. With several missing
acronyms in one pair, the candidates are shared, so the label is a pointer for manual review.

Outputs (--out):
  critical_by_kind.csv          model x kind group x scope: pairs with an error, rate, items
  acronym_renderings.csv        every missing acronym item of every model, with its label
  acronym_summary.csv           counts of the labels per model (all pairs and B-only pairs)
  critical_<B>_not_<A>.csv      N random pairs where B has an error and A has none
  summary.json

Usage:
  python -m defence_mt.critical_analysis --data data/upload/gold --results data/drive_outputs \\
      --out data/drive_outputs/analysis [--a M2 --b M4 --n 20]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from defence_mt import critical
from defence_mt.evaluate import (
    join_outputs,
    load_config,
    load_inputs,
    load_runs,
    write_json,
)

KIND_GROUPS = {'number': 'number', 'percent': 'number', 'acronym': 'acronym', 'unit': 'other'}
GROUP_ORDER = ['number', 'acronym', 'other']


def item_table(pairs, outputs, settings):
    """One row per (model, pair, source item): present in the reference and in the output."""
    acronyms = settings.get('acronyms', {})
    ignore = tuple(settings.get('ignore_acronyms', ()))
    rows = []
    for i, pair in enumerate(pairs.itertuples()):
        targets = {'reference': pair.en, **{k: v[i] for k, v in outputs.items()}}
        items, present = critical.check_against(pair.tr, targets, acronyms, ignore)
        for model in outputs:
            for j, item in enumerate(items):
                rows.append(
                    {
                        'model': model,
                        'pair_id': pair.pair_id,
                        'kind': item.kind,
                        'group': KIND_GROUPS[item.kind],
                        'item': item.text,
                        'in_reference': j in present['reference'],
                        'in_output': j in present[model],
                    }
                )
    table = pd.DataFrame(
        rows, columns=['model', 'pair_id', 'kind', 'group', 'item', 'in_reference', 'in_output']
    )
    table['missing'] = ~table.in_output
    table['missing_confirmed'] = table.missing & table.in_reference
    return table


def kind_breakdown(items, n_pairs, models):
    """Pairs with at least one missing item of a group (and of any kind), per model and scope."""
    rows = []
    for model in models:
        mine = items[items.model == model]
        for scope, column in (('all', 'missing'), ('confirmed', 'missing_confirmed')):
            flagged = mine[mine[column]]
            groups = [(g, flagged[flagged.group == g]) for g in GROUP_ORDER]
            groups += [(f'kind:{k}', flagged[flagged.kind == k]) for k in critical.KINDS]
            groups.append(('any', flagged))
            for name, part in groups:
                pairs_with_error = part.pair_id.nunique()
                rows.append(
                    {
                        'model': model,
                        'scope': scope,
                        'group': name,
                        'pairs_with_error': pairs_with_error,
                        'error_rate': round(pairs_with_error / n_pairs, 4),
                        'missing_items': len(part),
                    }
                )
    return pd.DataFrame(rows)


def _new_acronyms(hyp, source):
    """All-capitals tokens of the output that the source does not contain."""
    folded_source = critical.ascii_fold(source)
    return [
        a
        for a in critical.find_acronyms(hyp)
        if not critical._acronym_form_present(critical.ascii_fold(a), folded_source)
    ]


def acronym_rendering(source, reference, hyp):
    candidates = _new_acronyms(hyp, source)
    in_reference = [a for a in candidates if critical._acronym_form_present(a, reference)]
    if in_reference:
        return 'reference_acronym', in_reference
    if candidates:
        return 'other_acronym', candidates
    return 'not_found', []


def acronym_table(items, pairs, outputs):
    """Every missing acronym item with its rendering label."""
    texts = pairs.set_index('pair_id')
    hyps = {k: dict(zip(pairs.pair_id, v, strict=True)) for k, v in outputs.items()}
    missing = items[(items.kind == 'acronym') & items.missing]
    rows = []
    for row in missing.itertuples():
        source, reference = texts.tr[row.pair_id], texts.en[row.pair_id]
        label, candidates = acronym_rendering(source, reference, hyps[row.model][row.pair_id])
        rows.append(
            {
                'model': row.model,
                'pair_id': row.pair_id,
                'acronym': row.item,
                'in_reference': row.in_reference,
                'rendering': label,
                'output_acronyms': ', '.join(candidates),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            'model',
            'pair_id',
            'acronym',
            'in_reference',
            'rendering',
            'output_acronyms',
        ],
    )


def error_pairs(items, model, column='missing'):
    return set(items.pair_id[(items.model == model) & items[column]])


def discordant_examples(items, acronyms, pairs, outputs, a, b, n, seed):
    """n random pairs where b misses an item and a misses none (scope: all)."""
    only_b = sorted(error_pairs(items, b) - error_pairs(items, a))
    chosen = pd.Series(only_b, dtype=str)
    if len(chosen) > n:
        chosen = chosen.sample(n=n, random_state=seed)
    chosen = sorted(chosen)
    texts = pairs.set_index('pair_id')
    hyps = {k: dict(zip(pairs.pair_id, v, strict=True)) for k, v in outputs.items()}
    flagged = items[(items.model == b) & items.missing]
    renders = acronyms[acronyms.model == b].set_index(['pair_id', 'acronym'])
    rows = []
    for pair_id in chosen:
        mine = flagged[flagged.pair_id == pair_id]
        acronym_notes = []
        for item in mine[mine.kind == 'acronym'].item:
            rendering = renders.loc[(pair_id, item)]
            arrow = f' -> {rendering.output_acronyms}' if rendering.output_acronyms else ''
            acronym_notes.append(f'{item}{arrow} ({rendering.rendering})')
        rows.append(
            {
                'pair_id': pair_id,
                'category': texts.category[pair_id],
                'flagged_items': '; '.join(f'{r.kind}: {r.item}' for r in mine.itertuples()),
                'flagged_confirmed': '; '.join(
                    f'{r.kind}: {r.item}' for r in mine[mine.missing_confirmed].itertuples()
                ),
                'acronym_rendering': '; '.join(acronym_notes),
                'tr': texts.tr[pair_id],
                'en': texts.en[pair_id],
                f'{a}_hyp': hyps[a][pair_id],
                f'{b}_hyp': hyps[b][pair_id],
            }
        )
    return pd.DataFrame(rows), len(only_b)


def acronym_summary(acronyms, only_b_pairs, b):
    rows = []
    for model, part in acronyms.groupby('model'):
        rows.append({'model': model, 'pairs': 'all', **_label_counts(part)})
    part = acronyms[(acronyms.model == b) & acronyms.pair_id.isin(only_b_pairs)]
    rows.append({'model': b, 'pairs': 'only_b', **_label_counts(part)})
    return pd.DataFrame(rows)


def _label_counts(part):
    counts = part.rendering.value_counts()
    return {
        'missing_acronyms': len(part),
        'reference_acronym': int(counts.get('reference_acronym', 0)),
        'other_acronym': int(counts.get('other_acronym', 0)),
        'not_found': int(counts.get('not_found', 0)),
    }


def stored_rates(results_dir, models):
    """Critical error rates of an earlier evaluate run, if its outputs sit next to the results."""
    rates = {}
    for model in models:
        path = Path(results_dir) / 'eval' / model / 'metrics.json'
        if path.exists():
            metrics = json.loads(path.read_text())['critical']
            rates[model] = (metrics['error_rate'], metrics['confirmed_error_rate'])
    return rates


def run(data_dir, results_dir, out_dir, config, a='M2', b='M4', n=20, seed=42):
    settings = config['evaluate']
    inputs = load_inputs(data_dir, config)
    runs = load_runs(results_dir, inputs['manifest'])
    for key in (a, b):
        if key not in runs:
            raise FileNotFoundError(f'no run of {key} under {Path(results_dir) / "runs"}')
    pairs = inputs['benchmark']
    outputs = {k: join_outputs(pairs, r['predictions']).hyp.tolist() for k, r in runs.items()}
    items = item_table(pairs, outputs, settings['critical'])
    breakdown = kind_breakdown(items, len(pairs), sorted(outputs))
    acronyms = acronym_table(items, pairs, outputs)
    examples, n_only_b = discordant_examples(items, acronyms, pairs, outputs, a, b, n, seed)
    only_b = error_pairs(items, b) - error_pairs(items, a)
    summary_table = acronym_summary(acronyms, only_b, b)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    breakdown.to_csv(out_dir / 'critical_by_kind.csv', index=False)
    acronyms.to_csv(out_dir / 'acronym_renderings.csv', index=False)
    summary_table.to_csv(out_dir / 'acronym_summary.csv', index=False)
    examples.to_csv(out_dir / f'critical_{b}_not_{a}.csv', index=False)

    any_rows = breakdown[breakdown.group == 'any'].set_index(['model', 'scope']).error_rate
    stored = stored_rates(results_dir, sorted(outputs))
    mismatched = {
        m: {'stored': s, 'here': (any_rows[m, 'all'], any_rows[m, 'confirmed'])}
        for m, s in stored.items()
        if tuple(s) != (any_rows[m, 'all'], any_rows[m, 'confirmed'])
    }
    summary = {
        'pairs': len(pairs),
        'run_ids': {k: r['run']['run_id'] for k, r in runs.items()},
        'comparison': {'a': a, 'b': b},
        'pairs_error_only_b': n_only_b,
        'pairs_error_only_a': len(error_pairs(items, a) - error_pairs(items, b)),
        'examples': len(examples),
        'seed': seed,
        'acronym_summary': summary_table.to_dict('records'),
        'rates_match_stored_eval': not mismatched if stored else None,
        'rate_mismatches': mismatched,
    }
    write_json(out_dir / 'summary.json', summary)
    return {
        'items': items,
        'breakdown': breakdown,
        'acronyms': acronyms,
        'examples': examples,
        'acronym_summary': summary_table,
        'summary': summary,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--data', required=True, help='folder with the benchmark (gold)')
    parser.add_argument('--results', required=True, help='folder with predictions/ and runs/')
    parser.add_argument('--out', required=True)
    parser.add_argument('--config', default=None)
    parser.add_argument('--a', default='M2', help='baseline model')
    parser.add_argument('--b', default='M4', help='model whose extra errors are listed')
    parser.add_argument('--n', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    result = run(
        args.data,
        args.results,
        args.out,
        load_config(args.config),
        args.a,
        args.b,
        args.n,
        args.seed,
    )
    table = result['breakdown']
    table = table[~table.group.str.startswith('kind:')]
    with pd.option_context('display.width', 200):
        print(
            table.pivot_table(
                index=['scope', 'group'], columns='model', values='pairs_with_error'
            ).to_string()
        )
        print(result['acronym_summary'].to_string(index=False))
    summary = result['summary']
    print(
        f'{args.b} errs and {args.a} does not: {summary["pairs_error_only_b"]} pairs '
        f'(reverse: {summary["pairs_error_only_a"]}); rates match stored eval: '
        f'{summary["rates_match_stored_eval"]}'
    )


if __name__ == '__main__':
    main()
