import json
from pathlib import Path

import pandas as pd
import pytest

from defence_mt import lora
from defence_mt.evaluate import load_config, load_runs

CONFIG = {'split': {'near_duplicate_threshold': 0.9}}
REAL_DATA = Path(__file__).resolve().parents[1] / 'data' / 'upload' / 'gold'

TEST_TR = 'İnsansız hava araçları sınır güvenliğinde giderek daha fazla kullanılmaktadır.'
TEST_EN = 'Unmanned aerial vehicles are increasingly used in border security.'
TEST_TITLE_TR = 'Türkiye’nin İHA İhracatı: Rekabet Analizi'
TEST_TITLE_EN = 'Turkey’s UAV Exports: A Competitiveness Analysis'


def pair(pair_id, split, article_id, tr, en, overlap=False, category='aviation'):
    return {
        'pair_id': pair_id,
        'pair_type': 'abstract',
        'split': split,
        'article_id': article_id,
        'category': category,
        'tr': tr,
        'en': en,
        'test_overlap': overlap,
    }


def title(article_id, split, tr, en):
    return {
        'pair_id': f'{article_id}-title',
        'pair_type': 'title',
        'split': split,
        'article_id': article_id,
        'category': 'aviation',
        'tr': tr,
        'en': en,
    }


def write_data(folder, pairs, titles):
    """A tiny gold folder: train articles 1-3, validation 4, test 9."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    splits = pd.DataFrame(
        {
            'article_id': [1, 2, 3, 4, 9],
            'category': ['aviation'] * 5,
            'year': [2020, 2021, 2022, 2023, 2026],
            'split': ['train', 'train', 'train', 'validation', 'test'],
        }
    )
    splits.to_parquet(folder / 'article_splits.parquet')
    pd.DataFrame(
        {
            'article_id': [9, 9, 9],
            'side': ['tr', 'en', 'tr'],
            'position': [0, 0, 1],
            'text': [TEST_TR, TEST_EN, 'Kısa cümle.'],
            'status': ['ok', 'ok', 'short'],
        }
    ).to_parquet(folder / 'sentences.parquet')
    pd.DataFrame(
        {
            'article_id': [9],
            'tr': [TEST_TITLE_TR],
            'en': [TEST_TITLE_EN],
            'similarity': [0.9],
            'length_ratio': [1.0],
        }
    ).to_parquet(folder / 'title_candidates.parquet')
    pd.DataFrame(
        [
            {
                'pair_id': '9-0-0',
                'article_id': 9,
                'category': 'aviation',
                'tr': TEST_TR,
                'en': TEST_EN,
            }
        ]
    ).to_parquet(folder / 'benchmark_test_v1.parquet')
    pd.DataFrame(pairs).to_parquet(folder / 'sentence_pairs.parquet')
    pd.DataFrame(titles).to_parquet(folder / 'title_pairs.parquet')
    return folder


CLEAN_PAIRS = [
    pair(
        '1-0-0',
        'train',
        1,
        'Savunma sanayii son yıllarda hızla büyümüştür.',
        'The defence industry has grown rapidly in recent years.',
    ),
    pair(
        '2-0-0',
        'train',
        2,
        'Havalimanı kapasitesi yolcu talebine göre planlanır.',
        'Airport capacity is planned according to passenger demand.',
    ),
    pair(
        '4-0-0',
        'validation',
        4,
        'Deniz güvenliği bölgesel istikrar için önemlidir.',
        'Maritime security is important for regional stability.',
    ),
    pair('9-0-0', 'test', 9, TEST_TR, TEST_EN),
]
CLEAN_TITLES = [
    title(1, 'train', 'Savunma Sanayiinde Büyüme', 'Growth in the Defence Industry'),
    title(4, 'validation', 'Deniz Güvenliği', 'Maritime Security'),
    title(9, 'test', TEST_TITLE_TR, TEST_TITLE_EN),
]


# ---------------------------------------------------------------- filter


def test_normalise_ignores_case_punctuation_and_spacing():
    assert lora.normalise('  İHA’lar,  SINIR güvenliğinde! ') == lora.normalise(
        'iha lar sınır güvenliğinde'
    )


def test_clean_data_keeps_train_titles_only_and_drops_nothing(tmp_path):
    data = lora.training_data(write_data(tmp_path, CLEAN_PAIRS, CLEAN_TITLES), CONFIG)
    assert data['train'].pair_id.tolist() == ['1-0-0', '1-title', '2-0-0']
    assert data['validation'].pair_id.tolist() == ['4-0-0']
    assert data['report']['dropped_total'] == 0
    assert data['report']['guard'] == 'passed'


def test_filter_drops_overlapping_pairs_and_titles(tmp_path):
    pairs = [
        *CLEAN_PAIRS,
        # stored flag from align.mark_test_overlaps
        pair(
            '3-0-0',
            'train',
            3,
            'Bu cümle işaretlidir ama metni farklıdır.',
            'This sentence is flagged but its text differs.',
            overlap=True,
        ),
        # the test source with different case and punctuation
        pair('3-1-1', 'train', 3, TEST_TR.upper().replace('.', ' !'), 'Some other English.'),
        # near duplicate of the test reference (one word changed)
        pair(
            '4-1-1',
            'validation',
            4,
            'Tamamen farklı bir Türkçe cümle yazıldı burada.',
            'Unmanned aerial vehicles are increasingly used in border securities.',
        ),
    ]
    titles = [
        *CLEAN_TITLES,
        # a train title that repeats the test title: title_pairs has no test_overlap column
        title(2, 'train', TEST_TITLE_TR.lower(), 'A different English title'),
    ]
    data = lora.training_data(write_data(tmp_path, pairs, titles), CONFIG)
    assert data['train'].pair_id.tolist() == ['1-0-0', '1-title', '2-0-0']
    assert data['validation'].pair_id.tolist() == ['4-0-0']
    report = {(r['split'], r['pair_type']): r for r in data['report']['filter']}
    assert report['train', 'abstract'] == {
        'split': 'train',
        'pair_type': 'abstract',
        'rows': 4,
        'stored_flag': 1,
        'near_duplicate': 0,
        'exact_match': 1,
        'dropped': 2,
        'kept': 2,
    }
    assert report['train', 'title']['dropped'] == 1
    assert report['validation', 'abstract']['near_duplicate'] == 1
    assert data['report']['dropped_total'] == 4
    dropped = {r['pair_id'] for r in data['report']['dropped_rows']}
    assert dropped == {'3-0-0', '3-1-1', '4-1-1', '2-title'}


# ---------------------------------------------------------------- guard


def guard_input(tmp_path, rows):
    material = lora.test_material(write_data(tmp_path, CLEAN_PAIRS, CLEAN_TITLES))
    frame = pd.DataFrame(rows).drop(columns='test_overlap', errors='ignore')
    return frame, material


def test_guard_passes_clean_rows(tmp_path):
    rows, material = guard_input(tmp_path, [CLEAN_PAIRS[0], CLEAN_TITLES[0]])
    lora.assert_no_leakage(rows, material)


def test_guard_stops_on_a_test_article(tmp_path):
    leaked = pair('9-5-5', 'train', 9, 'Yeni bir cümle burada yer alıyor.', 'A new sentence.')
    rows, material = guard_input(tmp_path, [CLEAN_PAIRS[0], leaked])
    with pytest.raises(lora.LeakageError, match='test articles'):
        lora.assert_no_leakage(rows, material)


def test_guard_stops_on_a_normalised_test_source(tmp_path):
    leaked = pair('2-3-3', 'train', 2, f'  {TEST_TR.upper()}  ', 'Another English sentence.')
    rows, material = guard_input(tmp_path, [CLEAN_PAIRS[0], leaked])
    with pytest.raises(lora.LeakageError, match='normalised test TR'):
        lora.assert_no_leakage(rows, material)


def test_guard_stops_on_a_repeated_test_title(tmp_path):
    leaked = title(2, 'train', TEST_TITLE_TR + '.', 'Some title')
    rows, material = guard_input(tmp_path, [CLEAN_PAIRS[0], leaked])
    with pytest.raises(lora.LeakageError, match="normalised test TR text {'title': 1}"):
        lora.assert_no_leakage(rows, material)


def test_guard_stops_on_a_test_target(tmp_path):
    leaked = pair('2-3-3', 'train', 2, 'Başka bir Türkçe cümle burada.', TEST_EN.lower())
    rows, material = guard_input(tmp_path, [leaked])
    with pytest.raises(lora.LeakageError, match='normalised test EN'):
        lora.assert_no_leakage(rows, material)


def test_guard_stops_on_wrong_split_and_validation_titles(tmp_path):
    moved = pair('4-7-7', 'train', 4, 'Doğrulama makalesinden bir cümle.', 'A validation row.')
    rows, material = guard_input(tmp_path, [moved, CLEAN_TITLES[1]])
    with pytest.raises(lora.LeakageError) as error:
        lora.assert_no_leakage(rows, material)
    assert 'split differs' in str(error.value)
    assert 'both train and validation' in str(error.value)
    assert '1 non-train titles' in str(error.value)


@pytest.mark.skipif(not (REAL_DATA / 'sentence_pairs.parquet').exists(), reason='no local data')
def test_real_data_passes_the_guard():
    data = lora.training_data(REAL_DATA, load_config())
    assert data['report']['guard'] == 'passed'
    assert set(data['validation'].pair_type) == {'abstract'}
    test_ids = lora.test_material(REAL_DATA)['article_ids']
    assert not set(data['train'].article_id) & test_ids
    assert not set(data['validation'].article_id) & test_ids


# ---------------------------------------------------------------- punctuation (M4norm)

PUNCTUATION = load_config()['punctuation']['map']


def test_punctuation_normalises_both_sides_and_the_guard_still_runs(tmp_path):
    pairs = [
        pair('1-0-0', 'train', 1, 'Türkiye’nin 2015–2025 hedefi.', 'Turkey’s 2015–2025 goal.'),
        *CLEAN_PAIRS[1:],
    ]
    folder = write_data(tmp_path, pairs, CLEAN_TITLES)
    raw = lora.training_data(folder, CONFIG)
    data = lora.training_data(folder, CONFIG, punctuation=PUNCTUATION)
    row = data['train'].set_index('pair_id').loc['1-0-0']
    assert (row.tr, row.en) == ("Türkiye'nin 2015-2025 hedefi.", "Turkey's 2015-2025 goal.")
    assert data['report']['punctuation']['rows_changed'] == {'tr': 1, 'en': 1}
    assert data['report']['guard'] == 'passed'
    assert 'punctuation' not in raw['report']
    assert raw['train'].set_index('pair_id').loc['1-0-0'].en == 'Turkey’s 2015–2025 goal.'


def test_normalised_test_text_is_still_caught_by_the_guard(tmp_path):
    pairs = [*CLEAN_PAIRS, pair('2-1-1', 'train', 2, 'Başka bir cümle.', TEST_TITLE_EN)]
    folder = write_data(tmp_path, pairs, CLEAN_TITLES)
    data = lora.training_data(folder, CONFIG, punctuation=PUNCTUATION)
    assert '2-1-1' not in set(data['train'].pair_id)  # dropped by the filter, as without the map


def test_fingerprint_has_the_punctuation_map_only_when_it_is_used():
    settings = load_config()['lora']
    plain = lora.fingerprint_extra(settings, {'max_source_tokens': 1}, {'total_steps': 2})
    assert 'punctuation' not in plain
    used = lora.fingerprint_extra(
        settings, {'max_source_tokens': 1}, {'total_steps': 2}, {'map': PUNCTUATION}
    )
    assert used['punctuation'] == PUNCTUATION


def test_train_stops_and_lists_characters_left_after_normalisation(tmp_path, monkeypatch):
    pytest.importorskip('transformers')
    from defence_mt.punctuation import UnknownTokenError

    class Tokenizer:
        unk_token_id = 3

        def __call__(self, text, add_special_tokens=False):
            return {'input_ids': [3 if c == '\uf044' else 10 for c in text]}

    data = lora.training_data(
        write_data(
            tmp_path,
            [pair('1-0-0', 'train', 1, 'Fark 5\uf044.', 'A 5\uf044 gap.'), *CLEAN_PAIRS[1:]],
            CLEAN_TITLES,
        ),
        CONFIG,
        punctuation=PUNCTUATION,
    )
    monkeypatch.setattr(lora, 'load_tokenizer', lambda settings: Tokenizer())
    with pytest.raises(UnknownTokenError, match='train en: 1 of 3 rows.*U\\+F044'):
        lora.train(tmp_path, tmp_path / 'out', load_config(), data=data, allow_cpu=True)
    assert not (tmp_path / 'out' / 'checkpoints').exists()


@pytest.mark.skipif(
    not (REAL_DATA / 'sentence_pairs.parquet').exists()
    or not (REAL_DATA.parents[1] / 'drive_outputs' / 'lora' / 'run_state.json').exists(),
    reason='no local data or no M4 run',
)
def test_m4_fingerprint_is_still_the_one_its_adapter_was_trained_with():
    from test_punctuation import nllb_tokenizer

    tokenizer = nllb_tokenizer()
    config = load_config()
    settings = config['lora']
    data = lora.training_data(REAL_DATA, config)
    limits = lora.length_limits(tokenizer, data['train'], settings['max_len_percentile'])
    steps = lora.plan_steps(settings, len(data['train']))
    fingerprint = lora.data_fingerprint(
        {'train': data['train'], 'validation': data['validation']},
        lora.fingerprint_extra(settings, limits, steps),
    )
    stored = REAL_DATA.parents[1] / 'drive_outputs' / 'lora' / 'run_state.json'
    assert fingerprint == json.loads(stored.read_text())['data_fingerprint']


# ---------------------------------------------------------------- training helpers


def test_plan_steps_and_warmup():
    settings = load_config()['lora']
    steps = lora.plan_steps(settings, 8525)
    assert steps['steps_per_epoch'] == 533
    assert steps['total_steps'] == 533 * settings['epochs']
    assert steps['warmup_steps'] == 80  # ceil(0.05 * 1599)
    assert (
        lora.plan_steps(settings, 100, pilot=True)['total_steps'] == settings['pilot']['max_steps']
    )


def test_lora_settings_follow_the_plan():
    settings = load_config()['lora']
    assert (settings['r'], settings['alpha'], settings['dropout']) == (16, 32, 0.05)
    assert settings['target_modules'] == ['q_proj', 'k_proj', 'v_proj', 'out_proj']
    assert (settings['learning_rate'], settings['warmup_ratio'], settings['max_grad_norm']) == (
        1e-4,
        0.05,
        1.0,
    )
    assert settings['base_revision'] == 'f8d333a098d19b4fd9a8b18f94170487ad3f821d'


def test_loss_log_has_baseline_train_and_validation_rows(tmp_path):
    history = [
        {'loss': 3.0, 'learning_rate': 1e-5, 'grad_norm': 1.2, 'epoch': 0.1, 'step': 1},
        {'loss': 2.5, 'learning_rate': 1e-4, 'grad_norm': 0.9, 'epoch': 0.5, 'step': 10},
        {'eval_loss': 2.2, 'epoch': 1.0, 'step': 20},
        {'train_runtime': 12.0, 'step': 20},
    ]
    table = lora.write_loss_log(tmp_path / 'loss_log.csv', history, baseline=2.9)
    assert table.kind.tolist() == ['validation', 'train', 'train', 'validation']
    assert table.step.tolist() == [0, 1, 10, 20]
    assert pd.read_csv(tmp_path / 'loss_log.csv').loss.tolist() == [2.9, 3.0, 2.5, 2.2]


def test_loss_callback_stops_on_nan():
    pytest.importorskip('transformers')
    loss_log, _ = lora.make_callbacks(None, None)

    class State:
        global_step = 7
        is_world_process_zero = True
        log_history = []

    with pytest.raises(FloatingPointError, match='step 7'):
        loss_log.on_log(None, State(), None, logs={'loss': float('nan')})


# ---------------------------------------------------------------- evaluation picks up M4


def test_evaluation_loads_m4_runs(tmp_path):
    from defence_mt.evaluate import file_sha256

    manifest = {'content_sha256': 'abc'}
    for sub in ('runs', 'predictions'):
        (tmp_path / sub).mkdir()
    for key in ('M2', 'M4'):
        path = tmp_path / 'predictions' / f'{key}.parquet'
        pd.DataFrame({'pair_id': ['p1'], 'hyp': [f'{key} output']}).to_parquet(path)
        run = {
            'run_id': f'{key}-20261208T100000Z',
            'model_key': key,
            'predictions_file_sha256': file_sha256(path),
            'data': {'test_content_sha256': 'abc'},
        }
        (tmp_path / 'runs' / f'{run["run_id"]}.json').write_text(json.dumps(run))
    assert sorted(load_runs(tmp_path, manifest)) == ['M2', 'M4']


def test_licence_table_says_m4_inherits_the_nllb_licence():
    licences = {row['key']: row for row in load_config()['evaluate']['licences']}
    assert licences['M4']['licence'] == licences['M2']['licence'] == 'CC-BY-NC-4.0'
    assert 'inherits' in licences['M4']['note']
