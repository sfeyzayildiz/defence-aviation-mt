import json
from pathlib import Path

import pandas as pd
import pytest

from defence_mt import evaluate, punctuation
from defence_mt.evaluate import load_config

MAP = load_config()['punctuation']['map']
ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = ROOT / 'data' / 'upload' / 'gold'


class FakeTokenizer:
    """Every character in `unknown` becomes <unk> (id 3); anything else is a normal piece."""

    unk_token_id = 3

    def __init__(self, unknown):
        self.unknown = set(unknown)

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [3 if c in self.unknown else 10 for c in text]}


def nllb_tokenizer():
    """The real NLLB tokenizer from the local Hugging Face cache, or skip."""
    pytest.importorskip('transformers')
    from transformers import AutoTokenizer

    settings = load_config()['lora']
    try:
        return AutoTokenizer.from_pretrained(
            settings['base_model'],
            revision=settings['base_revision'],
            src_lang=settings['src_lang'],
            tgt_lang=settings['tgt_lang'],
            local_files_only=True,
        )
    except OSError:
        pytest.skip('NLLB tokenizer not in the local cache')


# ---------------------------------------------------------------- normalisation


def test_map_replaces_quotes_dashes_and_symbol_font_sigma():
    text = 'Türkiye’nin “İHA” ihracatı 2015–2025 — ‘yeni’ «dönem» 5'
    assert punctuation.normalise_text(text, MAP) == (
        'Türkiye\'nin "İHA" ihracatı 2015-2025 - \'yeni\' "dönem" 5σ'
    )


def test_normalisation_is_idempotent_and_keeps_turkish_letters():
    text = 'Şırnak’ta ığdır–çğüöİ “x”'
    once = punctuation.normalise_text(text, MAP)
    assert punctuation.normalise_text(once, MAP) == once
    assert once == 'Şırnak\'ta ığdır-çğüöİ "x"'
    assert punctuation.normalise_text('plain ASCII - text', MAP) == 'plain ASCII - text'


def test_map_targets_have_no_unknown_characters_of_their_own():
    assert not set(''.join(MAP.values())) & set(MAP)


def test_normalise_frame_counts_changed_rows_per_column():
    frame = pd.DataFrame({'tr': ['a’b', 'ab'], 'en': ['x', 'y–z'], 'other': ['’', '’']})
    out, changed = punctuation.normalise_frame(frame, MAP)
    assert out.tr.tolist() == ["a'b", 'ab'] and out.en.tolist() == ['x', 'y-z']
    assert out.other.tolist() == ['’', '’']
    assert changed == {'tr': 1, 'en': 1}
    assert frame.tr.tolist() == ['a’b', 'ab']  # the input frame is not changed


# ---------------------------------------------------------------- <unk> check


def test_unknown_characters_counts_rows_and_characters():
    tokenizer = FakeTokenizer('’–')
    report = punctuation.unknown_characters(tokenizer, ['Turkey’s', '2015–2025 ’', 'clean'])
    assert report['rows'] == 2 and report['texts'] == 3
    assert report['characters'] == {'U+2019 ’': 2, 'U+2013 –': 1}


def test_assert_no_unknown_lists_the_remaining_characters_and_counts():
    tokenizer = FakeTokenizer('')
    frames = {
        'train': pd.DataFrame({'tr': ['ΔV', 'x'], 'en': ['5 and ', 'y']}),
        'validation': pd.DataFrame({'tr': ['a'], 'en': ['b']}),
    }
    report = punctuation.unknown_report(tokenizer, frames)
    with pytest.raises(punctuation.UnknownTokenError) as error:
        punctuation.assert_no_unknown(report)
    message = str(error.value)
    assert 'train en: 1 of 2 rows' in message
    assert 'U+F044  x2' in message
    assert 'validation' not in message
    punctuation.assert_no_unknown(
        punctuation.unknown_report(tokenizer, {'validation': frames['validation']})
    )


def test_real_tokenizer_drops_the_mapped_characters_but_not_their_replacements():
    tokenizer = nllb_tokenizer()
    ids = tokenizer('Turkey’s', add_special_tokens=False)['input_ids']
    assert tokenizer.decode(ids, skip_special_tokens=True) == 'Turkeys'
    for source, target in MAP.items():
        assert punctuation.unknown_characters(tokenizer, [source])['rows'] == 1, source
        assert punctuation.unknown_characters(tokenizer, [target])['rows'] == 0, target


@pytest.mark.skipif(not (REAL_DATA / 'sentence_pairs.parquet').exists(), reason='no local data')
def test_real_lora_data_has_no_unknown_after_normalisation():
    from defence_mt import lora

    tokenizer = nllb_tokenizer()
    config = load_config()
    raw = lora.training_data(REAL_DATA, config)
    report = punctuation.unknown_report(tokenizer, {'train': raw['train']})
    assert report['train']['en']['rows'] == 843
    data = lora.training_data(REAL_DATA, config, punctuation=MAP)
    assert data['report']['guard'] == 'passed'
    assert data['train'].pair_id.tolist() == raw['train'].pair_id.tolist()
    punctuation.assert_no_unknown(
        punctuation.unknown_report(
            tokenizer, {'train': data['train'], 'validation': data['validation']}
        )
    )


# ---------------------------------------------------------------- output checks


def test_possessive_retention_turkeys_and_glued_ranges():
    references = ['Turkey’s exports', "NATO's role", 'No possessive here', 'Iran’s plan']
    hypotheses = ["Turkey's exports", 'NATOs role', 'Turkeys here', 'Iran’s plan']
    checks = punctuation.possessive_retention(references, hypotheses)
    assert checks == {
        'references_with_possessive': 3,
        'possessive_kept': 2,
        'possessive_rate': 0.6667,
    }
    assert punctuation.turkeys(hypotheses) == 1
    ranges = punctuation.glued_ranges(
        ['2015–2025 dönemi', '%6,46–7,39 fark', '2003-2026 (tire)'],
        ['the 20152025 period', 'a 6.46-7.39 difference', '20032026'],
    )
    assert ranges == {'dash_ranges': 2, 'dash_ranges_glued': 1}


def test_robustness_table_normalises_both_sides_and_keeps_the_raw_scores():
    pytest.importorskip('sacrebleu')
    frame = pd.DataFrame(
        {
            'tr': ['Türkiye’nin 2015–2025 hedefleri.'],
            'en': ['Turkey’s goals for 2015–2025 are clear.'],
            'hyp': ["Turkey's goals for 2015-2025 are clear."],
        }
    )
    table = evaluate.robustness_table({'M2norm': frame}, MAP).iloc[0]
    assert table.BLEU < 100 and table.BLEU_norm == pytest.approx(100)
    assert table.BLEU_delta == pytest.approx(table.BLEU_norm - table.BLEU, abs=1e-3)
    assert frame.en.iloc[0] == 'Turkey’s goals for 2015–2025 are clear.'  # reference untouched


@pytest.mark.skipif(not (REAL_DATA / 'benchmark_test_v1.parquet').exists(), reason='no local data')
def test_frozen_benchmark_and_its_hash_are_unchanged():
    manifest = json.loads((ROOT / 'benchmarks' / 'benchmark_test_v1.json').read_text())
    assert evaluate.file_sha256(REAL_DATA / manifest['file']) == manifest['file_sha256']
    inputs = evaluate.load_inputs(REAL_DATA, load_config())
    assert inputs['benchmark'].en.str.contains('’').sum() > 0  # curly apostrophes still there
