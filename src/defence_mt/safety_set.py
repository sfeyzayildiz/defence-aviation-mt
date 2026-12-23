"""Safety/security contrast set: does a system keep "emniyet" (safety) and "güvenlik" (security)
apart?

The sentences come from the corpus, so only their ids are published
(benchmarks/safety_security_v1.csv); the text stays in the local data folder. Two groups:

  emniyet    "emniyet" in the source (police and public order skipped, see gate.py), no
             "güvenlik", and a human reference with a safety word and no security word
  guvenlik   aviation only: "güvenlik" in the source, no "emniyet", and a human reference with a
             security word and no safety word

The second group is there because a system that always writes "safety" would be perfect on the
first. In aviation abstracts the human translators themselves write "safety" for "güvenlik" in many
sentences; those are left out, so the set covers the clear cases only.

An output is `confused` when it has only the other word. `both` and `neither` are counted apart:
the words alone do not show whether they are wrong. The score is a word match, not a judgement of
the translation.

Fine-tuned models must be scored on validation and test sentences only (--unseen): they were
trained on the rest.

Usage:
  python -m defence_mt.safety_set build --pairs <gold>/sentence_pairs.parquet
  python -m defence_mt.safety_set translate --pairs ... --model M2 --out data/safety_set
  python -m defence_mt.safety_set translate --pairs ... --model translategemma:4b --out ...
  python -m defence_mt.safety_set score --outputs data/safety_set [--unseen]
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from defence_mt.gate import (
    EMNIYET,
    POLICE_SENSE,
    ROOT,
    SAFETY,
    SECURITY,
    load_settings,
    prepare,
)

SET_PATH = ROOT / 'benchmarks' / 'safety_security_v1.csv'
GUVENLIK = re.compile(r'\bgüvenli[kğ]\w*', re.I)
EXPECTED = {'emniyet': 'safety', 'guvenlik': 'security'}
OUTCOMES = ('correct', 'confused', 'both', 'neither')

# Same weights and length limits as the runs in the notebook.
MODELS = {
    'M1': {
        'id': 'Helsinki-NLP/opus-mt-tr-en',
        # The safetensors conversion of the notebook's revision 19c65427, whose .bin file recent
        # PyTorch refuses to load safely. Same output on all 30 test sentences of the set.
        'revision': 'a01ed04b0bd6624fb4f699e3a8d8880a7004e00f',
        'limits': (94, 85),
    },
    'M2': {
        'id': 'facebook/nllb-200-distilled-600M',
        'revision': 'f8d333a098d19b4fd9a8b18f94170487ad3f821d',
        'languages': ('tur_Latn', 'eng_Latn'),
        'limits': (114, 92),
    },
    'M3': {
        'id': 'facebook/m2m100_418M',
        'revision': '55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636',
        'languages': ('tr', 'en'),
        'limits': (117, 98),
    },
}
MODELS['M2norm'] = {**MODELS['M2'], 'normalise': True}

# Prompt format from https://ollama.com/library/translategemma; the two blank lines are required.
TRANSLATEGEMMA_PROMPT = (
    'You are a professional Turkish (tr) to English (en) translator. Your goal is to accurately '
    'convey the meaning and nuances of the original Turkish text while adhering to English '
    'grammar, vocabulary, and cultural sensitivities.\n'
    'Produce only the English translation, without any additional explanations or commentary. '
    'Please translate the following Turkish text into English:\n\n\n{text}'
)
OLLAMA = 'http://localhost:11434/api/chat'


# ---------------------------------------------------------------- the set


def wording(text):
    """'safety', 'security', 'both' or 'neither', by the words in an English text."""
    safety, security = bool(SAFETY.search(text)), bool(SECURITY.search(text))
    if safety and security:
        return 'both'
    return 'safety' if safety else 'security' if security else 'neither'


def source_group(text, category):
    if GUVENLIK.search(text):
        aviation_only = category == 'aviation' and not EMNIYET.search(text)
        return 'guvenlik' if aviation_only else None
    return 'emniyet' if EMNIYET.search(POLICE_SENSE.sub(' ', text)) else None


def build(pairs):
    """Ids of the contrast set. No text in the result."""
    groups = [source_group(t, c) for t, c in zip(pairs.tr, pairs.category, strict=True)]
    frame = pairs.assign(group=groups, reference=pairs.en.map(wording))
    frame = frame[frame.reference == frame.group.map(EXPECTED)]
    columns = ['pair_id', 'article_id', 'category', 'split', 'group']
    return frame[columns].sort_values(['group', 'pair_id']).reset_index(drop=True)


# ---------------------------------------------------------------- translation


def translate_seq2seq(texts, spec, batch_size=8, device='cpu', beams=4, candidates=1):
    """Beam search with the weights of spec, plus its LoRA `adapter` folder if it has one.

    With candidates > 1 every text gets a list: the best beams, most likely first."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source_language, target_language = spec.get('languages', (None, None))
    languages = {'src_lang': source_language} if source_language else {}
    tokenizer = AutoTokenizer.from_pretrained(spec['id'], revision=spec['revision'], **languages)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        spec['id'], revision=spec['revision'], dtype=torch.float32
    )
    if spec.get('adapter'):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(spec['adapter'])).merge_and_unload()
    if device == 'cuda':
        model = model.half()
    model = model.to(device).eval()
    options = {}
    if spec['id'].startswith('facebook/nllb'):
        options['forced_bos_token_id'] = tokenizer.convert_tokens_to_ids(target_language)
    elif target_language:
        options['forced_bos_token_id'] = tokenizer.get_lang_id(target_language)
    max_source, max_target = spec['limits']
    outputs = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        batch = tokenizer(
            [texts[i] for i in index],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=max_source,
        ).to(device)
        with torch.inference_mode():
            ids = model.generate(
                **batch,
                num_beams=beams,
                num_return_sequences=candidates,
                max_new_tokens=max_target,
                **options,
            )
        decoded = [t.strip() for t in tokenizer.batch_decode(ids, skip_special_tokens=True)]
        for row, i in enumerate(index):
            found = decoded[row * candidates : (row + 1) * candidates]
            outputs[i] = found if candidates > 1 else found[0]
    return outputs


def translate_ctranslate2(texts, spec, folder, beams=4, candidates=1):
    """translate_seq2seq for an NLLB model converted with CTranslate2, which is faster on a CPU:

    ct2-transformers-converter --model facebook/nllb-200-distilled-600M --revision <revision> \\
        --quantization float32 --output_dir <folder>
    """
    import ctranslate2
    from transformers import AutoTokenizer

    source_language, target_language = spec['languages']
    tokenizer = AutoTokenizer.from_pretrained(
        spec['id'], revision=spec['revision'], src_lang=source_language, tgt_lang=target_language
    )
    max_source, max_target = spec['limits']
    encoded = tokenizer(list(texts), truncation=True, max_length=max_source)['input_ids']
    results = ctranslate2.Translator(str(folder)).translate_batch(
        [tokenizer.convert_ids_to_tokens(ids) for ids in encoded],
        target_prefix=[[target_language]] * len(encoded),
        beam_size=beams,
        num_hypotheses=candidates,
        max_decoding_length=max_target,
        max_batch_size=max(1, 32 // beams),  # wide beams need much memory
    )
    outputs = []
    for result in results:
        ids = [tokenizer.convert_tokens_to_ids(h[1:]) for h in result.hypotheses]
        found = [tokenizer.decode(i, skip_special_tokens=True).strip() for i in ids]
        outputs.append(found if candidates > 1 else found[0])
    return outputs


def translate_ollama(texts, model, url=OLLAMA):
    """One request per sentence to a local Ollama server, without sampling."""
    outputs = []
    for number, text in enumerate(texts, 1):
        body = {
            'model': model,
            'messages': [{'role': 'user', 'content': TRANSLATEGEMMA_PROMPT.format(text=text)}],
            'stream': False,
            'options': {'temperature': 0, 'seed': 42, 'num_predict': 400},
        }
        request = urllib.request.Request(
            url, json.dumps(body).encode(), {'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            outputs.append(json.load(response)['message']['content'].strip())
        if number % 20 == 0:
            print(f'{number}/{len(texts)}', flush=True)
    return outputs


def translate(contrast, pairs, model):
    texts = pairs.set_index('pair_id').tr.loc[contrast.pair_id].tolist()
    if model in MODELS:
        spec = MODELS[model]
        if spec.get('normalise'):
            settings = load_settings()
            texts = [prepare(t, settings) for t in texts]
        outputs = translate_seq2seq(texts, spec)
    else:
        outputs = translate_ollama(texts, model)
    return pd.DataFrame({'pair_id': contrast.pair_id, 'hyp': outputs})


# ---------------------------------------------------------------- scores


def outcome(group, hypothesis):
    found = wording(hypothesis)
    if found in ('both', 'neither'):
        return found
    return 'correct' if found == EXPECTED[group] else 'confused'


def article_interval(confused, articles, samples=5000, seed=42):
    """95% bootstrap interval of the confusion rate. Articles are drawn, not sentences: the
    sentences of one abstract share their wording."""
    table = pd.DataFrame({'x': np.asarray(confused, float), 'a': np.asarray(articles)})
    grouped = table.groupby('a').x.agg(['sum', 'size']).to_numpy()
    drawn = np.random.default_rng(seed).integers(0, len(grouped), (samples, len(grouped)))
    totals = grouped[drawn].sum(axis=1)
    return tuple(np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5]).round(3))


def score(contrast, outputs):
    """One row per model and group; outputs maps a model name to a pair_id -> text series."""
    rows = []
    for model, hypotheses in outputs.items():
        missing = set(contrast.pair_id) - set(hypotheses.index)
        if missing:
            raise ValueError(f'{model}: no output for {len(missing)} sentences of the set')
        for group, part in contrast.groupby('group'):
            texts = hypotheses.loc[part.pair_id].fillna('')
            results = pd.Series([outcome(group, t) for t in texts])
            low, high = article_interval(results == 'confused', part.article_id)
            rows.append(
                {
                    'model': model,
                    'group': group,
                    'n': len(part),
                    'articles': part.article_id.nunique(),
                    **{o: int((results == o).sum()) for o in OUTCOMES},
                    'confusion_rate': round(float((results == 'confused').mean()), 3),
                    'ci_low': float(low),
                    'ci_high': float(high),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- command line


def output_path(folder, model):
    return Path(folder) / f'{re.sub(r"[^A-Za-z0-9.]+", "-", model)}.parquet'


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('build')
    command.add_argument('--pairs', required=True)
    command = commands.add_parser('translate')
    command.add_argument('--pairs', required=True)
    command.add_argument('--model', required=True, help='M1, M2, M2norm, M3 or an Ollama model')
    command.add_argument('--out', type=Path, required=True)
    command = commands.add_parser('score')
    command.add_argument('--outputs', type=Path, required=True)
    command.add_argument('--unseen', action='store_true', help='validation and test only')
    args = parser.parse_args(argv)

    if args.command == 'build':
        contrast = build(pd.read_parquet(args.pairs))
        contrast.to_csv(SET_PATH, index=False)
        print(contrast.groupby(['group', 'split']).size().to_string())
        return
    contrast = pd.read_csv(SET_PATH, dtype={'pair_id': str, 'article_id': str})
    if args.command == 'translate':
        result = translate(contrast, pd.read_parquet(args.pairs), args.model)
        args.out.mkdir(parents=True, exist_ok=True)
        path = output_path(args.out, args.model)
        result.to_parquet(path, index=False)
        print(f'{len(result)} translations written to {path}')
        return
    if args.unseen:
        contrast = contrast[contrast.split != 'train']
    outputs = {
        p.stem: pd.read_parquet(p).set_index('pair_id').hyp
        for p in sorted(args.outputs.glob('*.parquet'))
    }
    print(score(contrast, outputs).to_string(index=False))


if __name__ == '__main__':
    main()
