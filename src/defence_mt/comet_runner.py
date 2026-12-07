"""COMET scores in their own environment.

unbabel-comet needs numpy<2 and transformers<5, which would break the translation models, so
evaluate.py writes the inputs to a JSON file and runs this module with the Python of a
separate environment:

    <comet-python> -m defence_mt.comet_runner INPUT.json OUTPUT.json

Only the standard library, numpy, scipy and comet are imported here.

Scoring follows comet-compare: the checkpoint is loaded in fp16 with the embedding cache on,
and each system is scored separately. Segments flagged in the input (empty output or wrong
language) get 0. comet-compare's own bootstrap and paired t-test are then applied to the
zeroed segment scores of every system pair; the 95% intervals are percentiles of the same
resamples.
"""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np


def percentile_ci(samples):
    """95% interval with sacreBLEU's convention (1/40 of the sorted samples on each side)."""
    ordered = np.sort(np.asarray(samples, dtype='float64'))
    cut = len(ordered) // 40
    return [float(ordered[cut]), float(ordered[len(ordered) - cut - 1])]


def compare(seg_scores, names, num_splits, sample_ratio, seed):
    """comet-compare statistics for all pairs of systems; seg_scores is [systems x segments]."""
    from comet.cli.compare import bootstrap_resampling, pairwise_bootstrap
    from scipy import stats

    seg_scores = np.asarray(seg_scores, dtype='float32')
    np.random.seed(seed)  # comet-compare samples with the global numpy RNG
    population = seg_scores.shape[1]
    sys_scores = bootstrap_resampling(
        seg_scores, sample_size=max(int(population * sample_ratio), 1), num_splits=num_splits
    )
    systems = {
        name: {'score': float(seg_scores[i].mean()), 'ci95': percentile_ci(sys_scores[i])}
        for i, name in enumerate(names)
    }
    pairs = []
    for result in pairwise_bootstrap(sys_scores, list(names)):
        x, y = names.index(result['x_name']), names.index(result['y_name'])
        test = stats.ttest_rel(seg_scores[x], seg_scores[y], alternative='two-sided')
        pairs.append(
            {
                'x_name': result['x_name'],
                'y_name': result['y_name'],
                'bootstrap_resampling': result['bootstrap_resampling'],
                'paired_t-test': {
                    'statistic': float(test.statistic),
                    'p_value': float(test.pvalue),
                },
                'delta_y_minus_x': float(seg_scores[y].mean() - seg_scores[x].mean()),
                'delta_ci95': percentile_ci(sys_scores[y] - sys_scores[x]),
            }
        )
    return systems, pairs


def score(model_name, revision, sources, references, systems, batch_size):
    """Raw segment scores per system and a description of how they were computed."""
    import torch
    from comet import load_from_checkpoint
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=model_name, revision=revision))
    model = load_from_checkpoint(str(path / 'checkpoints' / 'model.ckpt'))
    model.eval()
    gpus = 1 if torch.cuda.is_available() else 0
    if gpus:
        model.half()
    model.set_embedding_cache()
    start = time.perf_counter()
    scores = {}
    for name, outputs in systems.items():
        samples = [
            {'src': s, 'mt': m, 'ref': r}
            for s, m, r in zip(sources, outputs, references, strict=True)
        ]
        prediction = model.predict(
            samples=samples,
            batch_size=batch_size,
            gpus=gpus,
            progress_bar=True,
            accelerator='auto' if gpus else 'cpu',
        )
        scores[name] = [float(s) for s in prediction.scores]
    info = {
        'model': model_name,
        'revision': revision,
        'checkpoint': str(path / 'checkpoints' / 'model.ckpt'),
        'fp16': bool(gpus),
        'device': torch.cuda.get_device_name() if gpus else 'cpu',
        'batch_size': batch_size,
        'seconds': round(time.perf_counter() - start, 2),
        'packages': {
            'unbabel-comet': version('unbabel-comet'),
            'setuptools': version('setuptools'),
            'torch': torch.__version__,
            'numpy': np.__version__,
            'python': sys.version.split()[0],
        },
    }
    return scores, info


def run(payload, score_fn=score):
    names = list(payload['systems'])
    raw, info = score_fn(
        payload['model'],
        payload['revision'],
        payload['sources'],
        payload['references'],
        payload['systems'],
        payload['batch_size'],
    )
    zeroed = {
        name: [0.0 if z else s for s, z in zip(raw[name], payload['zero'][name], strict=True)]
        for name in names
    }
    systems, pairs = compare(
        [zeroed[n] for n in names],
        names,
        payload['num_splits'],
        payload['sample_ratio'],
        payload['seed'],
    )
    return {
        **info,
        'statistics': {
            'method': 'comet-compare bootstrap_resampling + pairwise_bootstrap + ttest_rel',
            'num_splits': payload['num_splits'],
            'sample_ratio': payload['sample_ratio'],
            'seed': payload['seed'],
        },
        'pair_ids': payload['pair_ids'],
        'raw': raw,
        'zeroed': zeroed,
        'systems': systems,
        'pairs': pairs,
    }


def main():
    source, target = sys.argv[1:3]
    payload = json.loads(Path(source).read_text(encoding='utf-8'))
    result = run(payload)
    Path(target).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
