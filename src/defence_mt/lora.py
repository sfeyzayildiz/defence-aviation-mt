"""M4: LoRA fine-tuning of NLLB-200-distilled-600M on the training pairs and titles.

Training and validation data come from one function, `training_data`, which drops every row
that overlaps the test articles and then checks that nothing leaked:

  filter  A row is dropped (`test_overlap`) when its stored flag is set (sentence pairs, see
          align.mark_test_overlaps), when its TR or EN side is a near duplicate of a test
          sentence or title (character n-gram TF-IDF cosine >= split.near_duplicate_threshold),
          or when its normalised TR or EN side equals a test sentence or title. Title pairs
          have no stored flag, so the last two rules are what covers them. The test side is
          every sentence of the test articles (all statuses), the benchmark and the test titles.
  guard   After the filter, `assert_no_leakage` stops with LeakageError if a row comes from a
          test article, a row's split differs from its article's split, an article is both in
          train and validation, a title is not a train title, or a normalised TR/EN side still
          equals a test sentence or title.

Train = train sentence pairs + train titles; validation = validation sentence pairs only (no
validation or test titles, see the decision in .notes/PLAN.md).

Training (`train`): LoRA r/alpha/dropout and target modules from config `lora`, fp16 mixed
precision on the GPU (the base weights stay fp32, a T4 has no bf16), linear schedule with
warm-up, gradient clipping, fixed seed. Source and target are cut at the p99 token length of
the training data. Validation loss is computed before training (the untouched base model, step
0) and after every epoch; the adapter, optimiser and trainer state are saved after every epoch,
and a new call resumes from the last checkpoint. The best checkpoint by validation loss is
saved as adapter/ with a manifest and the loss log (loss_log.csv).

M4norm (punctuation ablation): the same, with `training_data(..., punctuation=map)`, which
replaces the characters that NLLB turns into <unk> (config `punctuation.map`, see
punctuation.py) on both sides of the train and validation rows after the filter and before the
guard. `train` then stops with UnknownTokenError, listing the characters, if any row still has
an <unk>. Every run records the <unk> counts of its data in the manifest (`unknown_tokens`).
The punctuation map enters the fingerprint only when it is used, so M4's fingerprint is
unchanged.

Pilot: LORA_PILOT_N=100 (or --pilot-n) trains on 100 random training rows for a few steps and
reports whether the loss falls, whether it hit NaN, the step time and an estimate of the full
run. Nothing is saved as M4.

Usage:
  python -m defence_mt.lora data --data data/upload/gold
  python -m defence_mt.lora lengths --data data/upload/gold
  python -m defence_mt.lora unknown --data data/upload/gold [--punctuation]
  python -m defence_mt.lora train --data data/upload/gold --out <dir> [--pilot-n 100]
  (CPU smoke test: --pilot-n 8 --max-steps 2 --batch-size 4 --eval-n 8 --allow-cpu)
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from defence_mt.align import near_duplicates
from defence_mt.clean import NON_WORD, turkish_lower
from defence_mt.evaluate import file_sha256, load_config, package_versions, run_code_version
from defence_mt.punctuation import assert_no_unknown, normalise_frame, unknown_report

ROWS_COLUMNS = ['pair_id', 'pair_type', 'split', 'article_id', 'category', 'tr', 'en']
LOSS_COLUMNS = ['step', 'epoch', 'kind', 'loss', 'learning_rate', 'grad_norm']


class LeakageError(RuntimeError):
    """Training or validation data overlaps the test articles."""


# ---------------------------------------------------------------- data and leakage guard


def normalise(text):
    """Key for exact-repeat checks, applied to both sides: NFC, Turkish lower case, dotless ı
    folded into i and accents dropped (so 'GIDEREK', 'giderek' and 'gíderek' match), then
    punctuation and spacing removed. Aggressive on purpose: a false match only drops a row."""
    text = turkish_lower(text).replace('ı', 'i')
    text = ''.join(c for c in unicodedata.normalize('NFKD', text) if not unicodedata.combining(c))
    return ' '.join(NON_WORD.sub(' ', text).split())


def test_material(data_dir):
    """Test article ids and every TR / EN text of the test articles (sentences and titles)."""
    data_dir = Path(data_dir)
    splits = pd.read_parquet(data_dir / 'article_splits.parquet')
    test_ids = set(splits.article_id[splits.split == 'test'])
    sentences = pd.read_parquet(data_dir / 'sentences.parquet')
    sentences = sentences[sentences.article_id.isin(test_ids)]
    titles = pd.read_parquet(data_dir / 'title_candidates.parquet')
    titles = titles[titles.article_id.isin(test_ids)]
    benchmark = pd.read_parquet(data_dir / 'benchmark_test_v1.parquet')
    texts = {}
    for side in ('tr', 'en'):
        found = [
            *sentences.text[sentences.side == side],
            *titles[side].dropna(),
            *benchmark[side],
        ]
        texts[side] = sorted(set(found))
    return {'article_ids': test_ids, 'tr': texts['tr'], 'en': texts['en'], 'splits': splits}


def candidate_rows(data_dir):
    """Train/validation sentence pairs and train titles, before the leakage filter."""
    data_dir = Path(data_dir)
    pairs = pd.read_parquet(data_dir / 'sentence_pairs.parquet')
    pairs = pairs[pairs.split.isin(['train', 'validation'])]
    titles = pd.read_parquet(data_dir / 'title_pairs.parquet')
    titles = titles[titles.split == 'train']
    rows = pd.concat(
        [
            pairs[[*ROWS_COLUMNS, 'test_overlap']].rename(columns={'test_overlap': 'stored_flag'}),
            titles[ROWS_COLUMNS].assign(stored_flag=False),
        ],
        ignore_index=True,
    )
    return rows.assign(stored_flag=rows.stored_flag.astype(bool))


def flag_test_overlap(rows, material, threshold):
    """Add the three overlap rules and their union, `test_overlap`."""
    rows = rows.reset_index(drop=True).copy()
    near = np.zeros(len(rows), dtype=bool)
    exact = np.zeros(len(rows), dtype=bool)
    for side in ('tr', 'en'):
        if len(rows) and material[side]:
            near[near_duplicates(rows[side].tolist(), material[side], threshold)] = True
        normalised = {normalise(t) for t in material[side]}
        exact |= rows[side].map(normalise).isin(normalised).to_numpy()
    rows['near_duplicate'] = near
    rows['exact_match'] = exact
    rows['test_overlap'] = rows.stored_flag | rows.near_duplicate | rows.exact_match
    return rows


def assert_no_leakage(rows, material):
    """Stop if any kept row comes from or repeats the test articles."""
    problems = []
    test_ids = material['article_ids']
    leaked = sorted(set(rows.article_id) & test_ids)
    if leaked:
        problems.append(f'{len(leaked)} test articles in the data, e.g. {leaked[:3]}')
    article_split = material['splits'].set_index('article_id').split
    wrong = rows[rows.article_id.map(article_split) != rows.split]
    if len(wrong):
        problems.append(
            f'{len(wrong)} rows whose split differs from their article, e.g. '
            f'{wrong.pair_id.iloc[0]}'
        )
    both = set(rows.article_id[rows.split == 'train']) & set(
        rows.article_id[rows.split == 'validation']
    )
    if both:
        problems.append(f'{len(both)} articles in both train and validation')
    titles = rows[rows.pair_type == 'title']
    if (titles.split != 'train').any():
        problems.append(f'{int((titles.split != "train").sum())} non-train titles')
    for side in ('tr', 'en'):
        normalised = {normalise(t) for t in material[side]}
        repeated = rows[rows[side].map(normalise).isin(normalised)]
        if len(repeated):
            kinds = repeated.pair_type.value_counts().to_dict()
            problems.append(
                f'{len(repeated)} rows repeat a normalised test {side.upper()} text {kinds}, '
                f'e.g. {repeated.pair_id.iloc[0]}'
            )
    if problems:
        raise LeakageError('test leakage in the LoRA data:\n' + '\n'.join(problems))


def filter_report(flagged):
    rows = []
    for (split, pair_type), group in flagged.groupby(['split', 'pair_type'], sort=True):
        rows.append(
            {
                'split': split,
                'pair_type': pair_type,
                'rows': len(group),
                'stored_flag': int(group.stored_flag.sum()),
                'near_duplicate': int(group.near_duplicate.sum()),
                'exact_match': int(group.exact_match.sum()),
                'dropped': int(group.test_overlap.sum()),
                'kept': int((~group.test_overlap).sum()),
            }
        )
    return rows


def training_data(data_dir, config, punctuation=None):
    """The only source of LoRA training and validation rows: filtered, then guarded.

    With punctuation (a character map, config `punctuation.map`), both sides of every kept row
    are normalised before the guard runs (M4norm)."""
    material = test_material(data_dir)
    flagged = flag_test_overlap(
        candidate_rows(data_dir), material, config['split']['near_duplicate_threshold']
    )
    kept = flagged[~flagged.test_overlap].reset_index(drop=True)
    changed = None
    if punctuation:
        kept, changed = normalise_frame(kept, punctuation)
    assert_no_leakage(kept, material)
    columns = ROWS_COLUMNS
    train = kept[kept.split == 'train'][columns].sort_values('pair_id').reset_index(drop=True)
    validation = (
        kept[kept.split == 'validation'][columns].sort_values('pair_id').reset_index(drop=True)
    )
    report = {
        'filter': filter_report(flagged),
        'dropped_total': int(flagged.test_overlap.sum()),
        'dropped_rows': flagged.loc[
            flagged.test_overlap,
            ['pair_id', 'pair_type', 'split', 'stored_flag', 'near_duplicate', 'exact_match'],
        ].to_dict('records'),
        'near_duplicate_threshold': config['split']['near_duplicate_threshold'],
        'test_texts': {'tr': len(material['tr']), 'en': len(material['en'])},
        'test_articles': len(material['article_ids']),
        'train': {
            'rows': len(train),
            **{k: int(v) for k, v in train.pair_type.value_counts().items()},
        },
        'validation': {
            'rows': len(validation),
            **{k: int(v) for k, v in validation.pair_type.value_counts().items()},
        },
        'guard': 'passed',
    }
    if punctuation:
        report['punctuation'] = {'map': dict(punctuation), 'rows_changed': changed}
    return {'train': train, 'validation': validation, 'report': report}


def fingerprint_extra(settings, limits, steps, punctuation=None):
    """Settings that make a training run; the punctuation map only when it is used, so the
    fingerprint of M4 (no map) is the one its checkpoints were saved with."""
    extra = {
        'lora': {k: v for k, v in settings.items() if k != 'pilot'},
        'limits': limits,
        'steps': steps,
    }
    if punctuation:
        extra['punctuation'] = punctuation['map']
    return extra


def data_fingerprint(frames, extra):
    digest = hashlib.sha256()
    for name, frame in frames.items():
        digest.update(name.encode())
        for row in frame[['pair_id', 'tr', 'en']].itertuples(index=False):
            digest.update('\t'.join(map(str, row)).encode() + b'\n')
    digest.update(json.dumps(extra, sort_keys=True).encode())
    return digest.hexdigest()


# ---------------------------------------------------------------- tokens and lengths


def load_tokenizer(settings):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        settings['base_model'],
        revision=settings['base_revision'],
        src_lang=settings['src_lang'],
        tgt_lang=settings['tgt_lang'],
    )


def token_lengths(tokenizer, frame):
    source = tokenizer(frame.tr.tolist())['input_ids']
    target = tokenizer(text_target=frame.en.tolist())['input_ids']
    return np.array([len(x) for x in source]), np.array([len(x) for x in target])


def length_limits(tokenizer, frame, percentile):
    source, target = token_lengths(tokenizer, frame)
    return {
        'percentile': percentile,
        'max_source_tokens': int(math.ceil(np.percentile(source, percentile))),
        'max_target_tokens': int(math.ceil(np.percentile(target, percentile))),
        'rows': len(frame),
    }


def encode(tokenizer, frame, limits):
    """Token ids cut at the limits, and how many rows were cut on each side."""
    source = tokenizer(frame.tr.tolist(), truncation=True, max_length=limits['max_source_tokens'])
    target = tokenizer(
        text_target=frame.en.tolist(), truncation=True, max_length=limits['max_target_tokens']
    )
    full_source, full_target = token_lengths(tokenizer, frame)
    features = [
        {'input_ids': s, 'attention_mask': m, 'labels': t}
        for s, m, t in zip(
            source['input_ids'], source['attention_mask'], target['input_ids'], strict=True
        )
    ]
    cut = {
        'source': int((full_source > limits['max_source_tokens']).sum()),
        'target': int((full_target > limits['max_target_tokens']).sum()),
    }
    return features, cut


# ---------------------------------------------------------------- loss log


def loss_rows(log_history, baseline=None):
    rows = []
    if baseline is not None:
        rows.append({'step': 0, 'epoch': 0.0, 'kind': 'validation', 'loss': baseline})
    for entry in log_history:
        if 'loss' in entry:
            rows.append(
                {
                    'step': entry['step'],
                    'epoch': entry.get('epoch'),
                    'kind': 'train',
                    'loss': entry['loss'],
                    'learning_rate': entry.get('learning_rate'),
                    'grad_norm': entry.get('grad_norm'),
                }
            )
        if 'eval_loss' in entry:
            rows.append(
                {
                    'step': entry['step'],
                    'epoch': entry.get('epoch'),
                    'kind': 'validation',
                    'loss': entry['eval_loss'],
                }
            )
    return pd.DataFrame(rows, columns=LOSS_COLUMNS)


def write_loss_log(path, log_history, baseline=None):
    """Rewritten from the trainer state each time, so a resumed run never repeats rows."""
    table = loss_rows(log_history, baseline)
    tmp = Path(path).with_suffix('.tmp')
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return table


def make_callbacks(loss_path, baseline):
    from transformers import TrainerCallback

    class LossLog(TrainerCallback):
        """Writes the loss log after every logging step and stops on a non-finite loss."""

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            for key in ('loss', 'eval_loss'):
                if key in logs and not math.isfinite(logs[key]):
                    raise FloatingPointError(f'{key} is {logs[key]} at step {state.global_step}')
            if loss_path is not None and state.is_world_process_zero:
                write_loss_log(loss_path, state.log_history, baseline)

    class StepTimer(TrainerCallback):
        def __init__(self):
            self.times = []

        def on_step_end(self, args, state, control, **kwargs):
            self.times.append(time.perf_counter())

    return LossLog(), StepTimer()


# ---------------------------------------------------------------- training


def _device(allow_cpu):
    import torch

    if torch.cuda.is_available():
        return 'cuda'
    if not allow_cpu:
        raise RuntimeError('LoRA training needs a GPU (pass allow_cpu for a CPU smoke test)')
    return 'cpu'


def build_model(settings):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSeq2SeqLM

    # fp32 master weights; fp16 autocast is switched on by the trainer on the GPU.
    model = AutoModelForSeq2SeqLM.from_pretrained(
        settings['base_model'], revision=settings['base_revision'], dtype=torch.float32
    )
    lora_config = LoraConfig(
        task_type='SEQ_2_SEQ_LM',
        r=settings['r'],
        lora_alpha=settings['alpha'],
        lora_dropout=settings['dropout'],
        target_modules=list(settings['target_modules']),
        bias='none',
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, {'trainable': trainable, 'total': total}


def training_arguments(settings, output_dir, device, steps, pilot):
    from transformers import TrainingArguments

    common = {
        'output_dir': str(output_dir),
        'per_device_train_batch_size': steps['batch_size'],
        'per_device_eval_batch_size': settings['eval_batch_size'],
        'gradient_accumulation_steps': settings['grad_accum'],
        'learning_rate': settings['learning_rate'],
        'lr_scheduler_type': 'linear',
        'warmup_steps': steps['warmup_steps'],
        'weight_decay': settings['weight_decay'],
        'max_grad_norm': settings['max_grad_norm'],
        'fp16': device == 'cuda',
        'seed': settings['seed'],
        'data_seed': settings['seed'],
        'label_names': ['labels'],
        # Only the loss is needed; keeping the logits (256k vocabulary) would fill the GPU.
        'prediction_loss_only': True,
        'report_to': 'none',
        'dataloader_num_workers': 0,
        'use_cpu': device == 'cpu',
    }
    if pilot:
        return TrainingArguments(
            **common,
            max_steps=steps['total_steps'],
            logging_steps=1,
            eval_strategy='no',
            save_strategy='no',
        )
    return TrainingArguments(
        **common,
        num_train_epochs=settings['epochs'],
        max_steps=steps['max_steps'] or -1,
        logging_steps=settings['logging_steps'],
        logging_first_step=True,
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
    )


def plan_steps(settings, n_train, batch_size=None, max_steps=None, pilot=False):
    batch_size = batch_size or settings['batch_size']
    per_epoch = math.ceil(n_train / (batch_size * settings['grad_accum']))
    if pilot:
        total = max_steps or settings['pilot']['max_steps']
    else:
        total = (
            min(max_steps, per_epoch * settings['epochs'])
            if max_steps
            else (per_epoch * settings['epochs'])
        )
    return {
        'rows': n_train,
        'batch_size': batch_size,
        'effective_batch_size': batch_size * settings['grad_accum'],
        'steps_per_epoch': per_epoch,
        'total_steps': total,
        'max_steps': max_steps,
        'warmup_steps': math.ceil(settings['warmup_ratio'] * total),
    }


def _peak_memory_mb(device):
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == 'cuda' else None


def _gpu_name(device):
    import torch

    return torch.cuda.get_device_name() if device == 'cuda' else None


def train(
    data_dir,
    out_dir,
    config,
    data=None,
    pilot_n=None,
    max_steps=None,
    batch_size=None,
    allow_cpu=False,
    eval_n=None,
    model_key='M4',
):
    """Full run (resumable) or, with pilot_n, a short pilot. Returns the manifest / report.

    Data made with a punctuation map (M4norm) must have no <unk> left: UnknownTokenError."""
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    settings = config['lora']
    device = _device(allow_cpu)
    set_seed(settings['seed'])
    data = data or training_data(data_dir, config)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(settings)
    punctuation = data['report'].get('punctuation')
    unknown = unknown_report(tokenizer, {'train': data['train'], 'validation': data['validation']})
    if punctuation:
        assert_no_unknown(unknown)
    # Limits always come from the full training data, so a pilot sees the real lengths.
    limits = length_limits(tokenizer, data['train'], settings['max_len_percentile'])
    train_rows, validation_rows = data['train'], data['validation']
    pilot = bool(pilot_n)
    if pilot:
        seed = settings['seed']
        train_rows = train_rows.sample(n=min(pilot_n, len(train_rows)), random_state=seed)
        eval_n = min(eval_n or settings['pilot']['eval_n'], len(validation_rows))
        validation_rows = validation_rows.sample(n=eval_n, random_state=seed)
    train_features, train_cut = encode(tokenizer, train_rows, limits)
    validation_features, validation_cut = encode(tokenizer, validation_rows, limits)
    steps = plan_steps(settings, len(train_features), batch_size, max_steps, pilot)
    fingerprint = data_fingerprint(
        {'train': train_rows, 'validation': validation_rows},
        fingerprint_extra(settings, limits, steps, punctuation),
    )

    manifest_path = out_dir / 'training_manifest.json'
    if not pilot and manifest_path.exists():
        done = json.loads(manifest_path.read_text())
        if done.get('data_fingerprint') == fingerprint and (out_dir / 'adapter').exists():
            print(f'adapter already trained ({done["run_id"]}); delete {out_dir} to retrain')
            return done
    checkpoints = out_dir / 'checkpoints'
    run_state = out_dir / 'run_state.json'
    last = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() and not pilot else None
    if last and json.loads(run_state.read_text())['data_fingerprint'] != fingerprint:
        raise RuntimeError(f'{checkpoints} belongs to other data or settings; move it away')
    if pilot:
        shutil.rmtree(checkpoints, ignore_errors=True)
    run_id = (
        json.loads(run_state.read_text())['run_id']
        if last
        else f'lora-{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}'
    )
    if not pilot:
        run_state.write_text(json.dumps({'run_id': run_id, 'data_fingerprint': fingerprint}))

    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model, parameters = build_model(settings)
    args = training_arguments(settings, checkpoints, device, steps, pilot)
    baseline_path = out_dir / 'baseline_eval.json'
    baseline = None
    if not pilot and baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())['eval_loss']
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_features,
        eval_dataset=validation_features,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8 if device == 'cuda' else None
        ),
        processing_class=tokenizer,
    )

    # Validation loss of the untouched base model (step 0 of the loss curve).
    first_eval_seconds = None
    if baseline is None:
        start = time.perf_counter()
        baseline = trainer.evaluate()['eval_loss']
        first_eval_seconds = time.perf_counter() - start
        if not math.isfinite(baseline):
            raise FloatingPointError(f'baseline validation loss is {baseline}')
        if not pilot:
            baseline_path.write_text(json.dumps({'eval_loss': baseline}))
    loss_path = None if pilot else out_dir / 'loss_log.csv'
    loss_log, timer = make_callbacks(loss_path, baseline)
    trainer.add_callback(loss_log)
    trainer.add_callback(timer)

    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=last)
    train_seconds = time.perf_counter() - start
    history = trainer.state.log_history

    if pilot:
        start = time.perf_counter()
        after = trainer.evaluate()['eval_loss']
        eval_seconds = time.perf_counter() - start
        return pilot_report(
            settings,
            data,
            history,
            timer.times,
            baseline,
            after,
            eval_seconds,
            len(validation_features),
            steps,
            limits,
            device,
            first_eval_seconds,
        )

    table = write_loss_log(loss_path, history, baseline)
    adapter_dir = out_dir / 'adapter'
    trainer.model.save_pretrained(adapter_dir)
    manifest = {
        'run_id': run_id,
        'model_key': model_key,
        'base_model': settings['base_model'],
        'base_revision': settings['base_revision'],
        'lora': {k: settings[k] for k in ('r', 'alpha', 'dropout', 'target_modules')},
        'optimisation': {
            k: settings[k]
            for k in (
                'learning_rate',
                'warmup_ratio',
                'weight_decay',
                'max_grad_norm',
                'epochs',
                'grad_accum',
                'seed',
            )
        },
        'steps': steps,
        'precision': 'fp16 mixed (fp32 weights)' if device == 'cuda' else 'fp32',
        'parameters': parameters,
        'length_limits': limits,
        'truncated': {'train': train_cut, 'validation': validation_cut},
        'data': {
            **data['report'],
            'dropped_rows': len(data['report']['dropped_rows']),
            'data_dir_files_sha256': {
                f: file_sha256(Path(data_dir) / f)
                for f in (
                    'sentence_pairs.parquet',
                    'title_pairs.parquet',
                    'article_splits.parquet',
                    'sentences.parquet',
                    'title_candidates.parquet',
                    'benchmark_test_v1.parquet',
                )
            },
        },
        'data_fingerprint': fingerprint,
        'unknown_tokens': unknown,
        'resumed_from': last,
        'global_steps': trainer.state.global_step,
        'epochs_completed': trainer.state.epoch,
        'baseline_eval_loss': baseline,
        'best_eval_loss': trainer.state.best_metric,
        'best_checkpoint': trainer.state.best_model_checkpoint,
        'final_train_loss': result.training_loss,
        'train_seconds_this_session': round(train_seconds, 1),
        'device': device,
        'gpu': _gpu_name(device),
        'peak_gpu_memory_mb': _peak_memory_mb(device),
        'packages': {**package_versions(), 'peft': _version('peft')},
        'code': run_code_version(),
        'loss_log_rows': len(table),
        'adapter_files_sha256': {
            p.name: file_sha256(p) for p in sorted(adapter_dir.iterdir()) if p.is_file()
        },
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }
    (out_dir / 'data_report.json').write_text(json.dumps(data['report'], indent=2))
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    return manifest


def _version(name):
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def pilot_report(
    settings,
    data,
    history,
    step_times,
    before,
    after,
    eval_seconds,
    eval_rows,
    steps,
    limits,
    device,
    first_eval_seconds,
):
    losses = [e['loss'] for e in history if 'loss' in e]
    window = max(1, min(5, len(losses) // 3))
    first, last = float(np.mean(losses[:window])), float(np.mean(losses[-window:]))
    # The first steps include CUDA warm-up; the median of the rest is the step time.
    gaps = np.diff(step_times)
    steady = gaps[2:] if len(gaps) > 4 else gaps
    seconds_per_step = float(np.median(steady)) if len(steady) else float('nan')
    full = plan_steps(settings, len(data['train']))
    eval_per_row = eval_seconds / eval_rows
    # A pilot with another batch size (CPU smoke test) is scaled per sample.
    scale = full['effective_batch_size'] / steps['effective_batch_size']
    train_minutes = full['total_steps'] * seconds_per_step * scale / 60
    eval_minutes = (settings['epochs'] + 1) * len(data['validation']) * eval_per_row / 60
    return {
        'device': device,
        'gpu': _gpu_name(device),
        'pilot_rows': {'train': steps['rows'], 'validation': eval_rows},
        'steps': len(losses),
        'losses': losses,
        'loss_first_steps': round(first, 4),
        'loss_last_steps': round(last, 4),
        'loss_falls': last < first,
        'validation_loss_before': round(before, 4),
        'validation_loss_after': round(after, 4),
        'non_finite': any(not math.isfinite(x) for x in losses),
        'seconds_per_step': round(seconds_per_step, 4),
        'steps_per_second': round(1 / seconds_per_step, 3),
        'samples_per_second': round(steps['effective_batch_size'] / seconds_per_step, 2),
        'eval_seconds_per_row': round(eval_per_row, 5),
        'first_eval_seconds': None if first_eval_seconds is None else round(first_eval_seconds, 1),
        'peak_gpu_memory_mb': _peak_memory_mb(device),
        'length_limits': limits,
        'full_run': {
            **full,
            'epochs': settings['epochs'],
            'train_rows': len(data['train']),
            'validation_rows': len(data['validation']),
            'seconds_per_step': round(seconds_per_step * scale, 4),
            'train_minutes': round(train_minutes, 1),
            'eval_minutes': round(eval_minutes, 1),
            'estimated_minutes': round(train_minutes + eval_minutes, 1),
        },
    }


def pilot_summary(report):
    full = report['full_run']
    return (
        f'pilot: {report["steps"]} steps on {report["device"]}, loss '
        f'{report["loss_first_steps"]} -> {report["loss_last_steps"]} '
        f'({"falls" if report["loss_falls"] else "does NOT fall"}), val loss '
        f'{report["validation_loss_before"]} -> {report["validation_loss_after"]}, '
        f'NaN/inf: {"yes" if report["non_finite"] else "no"}, '
        f'{report["steps_per_second"]} steps/s ({report["samples_per_second"]} samples/s)\n'
        f'full run estimate: {full["total_steps"]} steps x {full["seconds_per_step"]} s '
        f'= {full["train_minutes"]} min training + {full["eval_minutes"]} min validation '
        f'= ~{full["estimated_minutes"]} min ({full["epochs"]} epochs, '
        f'{full["train_rows"]} rows, batch {full["effective_batch_size"]})'
    )


# ---------------------------------------------------------------- command line


def print_filter(report):
    table = pd.DataFrame(report['filter'])
    print(table.to_string(index=False))
    print(
        f'dropped: {report["dropped_total"]}; train {report["train"]}, '
        f'validation {report["validation"]}; guard {report["guard"]}'
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['data', 'lengths', 'unknown', 'train'])
    parser.add_argument('--data', required=True, help='folder with the gold Parquet files')
    parser.add_argument('--out', default=None)
    parser.add_argument('--config', default=None)
    parser.add_argument('--pilot-n', type=int, default=None, help='default: $LORA_PILOT_N')
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--eval-n', type=int, default=None, help='pilot validation rows')
    parser.add_argument(
        '--punctuation', action='store_true', help='normalise with config punctuation.map (M4norm)'
    )
    parser.add_argument('--model-key', default=None, help='default: M4, or M4norm')
    args = parser.parse_args()
    config = load_config(args.config)
    punctuation = config['punctuation']['map'] if args.punctuation else None
    data = training_data(args.data, config, punctuation)
    if args.step == 'data':
        print_filter(data['report'])
        if args.out:
            Path(args.out).write_text(json.dumps(data['report'], indent=2))
        return
    if args.step == 'unknown':
        report = unknown_report(
            load_tokenizer(config['lora']),
            {'train': data['train'], 'validation': data['validation']},
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if punctuation:
            assert_no_unknown(report)
            print('no <unk> left')
        return
    if args.step == 'lengths':
        settings = config['lora']
        tokenizer = load_tokenizer(settings)
        pairs = data['train'][data['train'].pair_type == 'abstract']
        for name, frame in (('train pairs + titles', data['train']), ('train pairs', pairs)):
            print(name, length_limits(tokenizer, frame, settings['max_len_percentile']))
        return
    if not args.out:
        parser.error('train needs --out')
    pilot_n = args.pilot_n or int(os.environ.get('LORA_PILOT_N', '0')) or None
    result = train(
        args.data,
        args.out,
        config,
        data=data,
        pilot_n=pilot_n,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        allow_cpu=args.allow_cpu,
        eval_n=args.eval_n,
        model_key=args.model_key or ('M4norm' if punctuation else 'M4'),
    )
    if pilot_n:
        print(pilot_summary(result))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / 'pilot_report.json').write_text(json.dumps(result, indent=2))
    else:
        print(json.dumps({k: result[k] for k in ('run_id', 'best_eval_loss', 'best_checkpoint')}))


if __name__ == '__main__':
    main()
