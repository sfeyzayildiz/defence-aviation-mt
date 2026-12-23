import pandas as pd
import pytest

from defence_mt.rag import (
    compare_confusion,
    compare_systems,
    confusion_table,
    example_table,
    load_examples,
    load_outputs,
    messages,
    random_rows,
    read_lines,
    split_pairs,
    translate,
    unseen_scores,
)

TRAIN = pd.DataFrame(
    {
        'pair_id': ['t0', 't1', 't2'],
        'article_id': ['a', 'b', 'c'],
        'tr': ['bir', 'iki', 'üç'],
        'en': ['one', 'two', 'three'],
        'split': 'train',
    }
)
QUERIES = pd.DataFrame(
    {'pair_id': ['q0', 'q1'], 'article_id': ['a', 'z'], 'tr': ['dört', 'beş'], 'split': 'test'}
)


def test_examples_come_from_training_pairs_only():
    contrast = pd.DataFrame({'pair_id': ['t1']})
    train, queries = split_pairs(pd.concat([TRAIN, QUERIES]), contrast)
    assert set(train.split) == {'train'}
    assert queries.pair_id.tolist() == ['t1', 'q0', 'q1']


def test_training_pairs_that_repeat_a_test_sentence_are_dropped():
    pairs = pd.concat([TRAIN, QUERIES]).assign(test_overlap=lambda d: d.pair_id == 't1')
    train, _ = split_pairs(pairs, QUERIES)
    assert train.pair_id.tolist() == ['t0', 't2']


def test_unseen_scores_leave_out_training_sentences():
    contrast = pd.DataFrame(
        {
            'pair_id': ['1', '2', '3'],
            'article_id': ['a', 'b', 'c'],
            'split': ['train', 'test', 'validation'],
            'group': ['emniyet', 'emniyet', 'guvenlik'],
        }
    )
    pairs = pd.DataFrame({'pair_id': ['1', '2', '3'], 'en': ['safety', 'safety', 'security']})
    plain = pd.Series({'1': 'security', '2': 'security', '3': 'security'})
    row = unseen_scores(contrast, pairs, {'plain': plain}).iloc[0]
    assert (row.sentences, row.emniyet_confused, row.guvenlik_confused) == (2, 1, 0)


def test_random_examples_skip_the_own_article():
    for seed in range(20):
        rows = random_rows(['a', 'z'], TRAIN.article_id, k=2, seed=seed)
        assert 0 not in rows[0]
        assert all(len(set(r)) == 2 for r in rows)


def test_example_from_own_article_is_refused():
    assert example_table([[1, 2], [0, 1]], QUERIES, TRAIN).examples[0] == ['t1', 't2']
    with pytest.raises(ValueError, match='own article a'):
        example_table([[0, 1], [0, 1]], QUERIES, TRAIN)


def test_nearest_example_is_next_to_the_sentence():
    turns = messages('dört', [('bir', 'one'), ('iki', 'two')])
    assert [t['role'] for t in turns] == ['user', 'assistant', 'user', 'assistant', 'user']
    assert [t['content'] for t in turns if t['role'] == 'assistant'] == ['two', 'one']
    # Every user turn keeps the two blank lines that TranslateGemma needs.
    assert all('\n\n\n' in t['content'] for t in turns if t['role'] == 'user')
    assert turns[-1]['content'].endswith('dört')


def test_translate_resumes_and_refuses_other_settings(tmp_path):
    path = tmp_path / 'rag.jsonl'
    calls = []

    def answer(turns, model):
        calls.append(turns)
        return 'four'

    examples = {'q0': ['t1'], 'q1': ['t0']}
    translate(QUERIES.head(1), examples, TRAIN, path, 'm', answer)
    translate(QUERIES, examples, TRAIN, path, 'm', answer)
    assert [r['pair_id'] for r in read_lines(path)] == ['q0', 'q1']
    assert len(calls) == 2
    assert calls[0][1]['content'] == 'two'
    with pytest.raises(ValueError, match='other settings'):
        translate(QUERIES, {'q0': ['t2'], 'q1': ['t0']}, TRAIN, path, 'm', answer)


def test_compare_confusion_counts_both_directions():
    contrast = pd.DataFrame(
        {
            'pair_id': ['1', '2', '3'],
            'article_id': ['a', 'a', 'b'],
            'group': ['emniyet', 'emniyet', 'guvenlik'],
        }
    )
    plain = pd.Series({'1': 'security', '2': 'security', '3': 'security'})
    rag = pd.Series({'1': 'safety', '2': 'safety', '3': 'safety'})
    result = compare_confusion(contrast, plain, rag)
    assert (result['fixed'], result['broken'], result['articles_fixed']) == (2, 1, 1)
    assert result['p_mcnemar'] == 1.0


def test_unfinished_outputs_are_not_scored(tmp_path):
    translate(QUERIES.head(1), {}, TRAIN, tmp_path / 'plain.jsonl', 'm', lambda turns, model: 'x')
    with pytest.raises(ValueError, match='1 sentences are not translated'):
        load_outputs(tmp_path, QUERIES)


@pytest.mark.parametrize('rows', [[-1, 1], [1, 1], [1, 3], []])
def test_invalid_example_rows_are_rejected(rows):
    with pytest.raises(ValueError, match='invalid example'):
        example_table([rows], QUERIES.head(1), TRAIN)


def test_mismatched_pair_ids_are_rejected():
    with pytest.raises(ValueError, match='missing'):
        split_pairs(TRAIN, QUERIES)
    with pytest.raises(ValueError, match='duplicate'):
        split_pairs(pd.concat([TRAIN, TRAIN]), TRAIN)


def test_missing_or_leaky_example_ids_are_rejected(tmp_path):
    path = tmp_path / 'rag_examples.parquet'
    table = example_table([[1], [0]], QUERIES, TRAIN)
    table.head(1).to_parquet(path)
    with pytest.raises(ValueError, match='query IDs'):
        load_examples(tmp_path, 'rag', QUERIES, TRAIN, 1)
    table.assign(examples=[['t0'], ['t1']]).to_parquet(path)
    with pytest.raises(ValueError, match='own article'):
        load_examples(tmp_path, 'rag', QUERIES, TRAIN, 1)


def test_three_modes_checked_before_scoring(tmp_path):
    for mode in ('plain', 'random', 'rag'):
        if mode != 'plain':
            example_table([[1], [0]], QUERIES, TRAIN).to_parquet(
                tmp_path / f'{mode}_examples.parquet'
            )
        examples = load_examples(tmp_path, mode, QUERIES, TRAIN, 1)
        translate(QUERIES, examples, TRAIN, tmp_path / f'{mode}.jsonl', 'm', lambda t, m: 'x')
    assert len(load_outputs(tmp_path, QUERIES, train=TRAIN, k=1)) == 3
    with pytest.raises(ValueError, match='unexpected model'):
        load_outputs(tmp_path, QUERIES, model='another')
    example_table([[2], [0]], QUERIES, TRAIN).to_parquet(tmp_path / 'rag_examples.parquet')
    with pytest.raises(ValueError, match='unexpected examples'):
        load_outputs(tmp_path, QUERIES, train=TRAIN, k=1)
    path = tmp_path / 'rag.jsonl'
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match='duplicate'):
        load_outputs(tmp_path, QUERIES)


def test_direct_random_comparison_and_article_interval():
    contrast = QUERIES.assign(group='emniyet')
    good = pd.Series(['safety', 'safety'], index=QUERIES.pair_id)
    bad = pd.Series(['security', 'security'], index=QUERIES.pair_id)
    table = confusion_table(contrast, {'plain': good, 'random': bad, 'rag': good})
    direct = table.set_index(['baseline', 'mode']).loc[('random', 'rag')]
    assert direct.fixed == 2 and direct.broken == 0
    assert direct.change_pp == direct.article_ci_low_pp == direct.article_ci_high_pp == -100
    assert table.iloc[0].p_mcnemar == 1.0


def test_compare_systems_pairs_scores_and_tests():
    test = pd.DataFrame(
        {
            'pair_id': ['1-0-0', '2-0-0', '3-0-0'],
            'article_id': ['1', '2', '3'],
            'tr': ['Hız 10 km arttı.', 'NATO karar aldı.', 'Uçak 5 kez indi.'],
            'en': ['The speed rose by 10 km.', 'NATO decided.', 'The aircraft landed 5 times.'],
        }
    )
    terms = pd.DataFrame(
        {
            'pair_id': ['3-0-0'],
            'tr_key': ['uçak'],
            'tr': ['uçak'],
            'en': ['aircraft'],
            'gold': [False],
            'frequency_band': [None],
            'generic': [False],
        }
    )
    outputs = {
        'M4norm': pd.Series(['The speed rose.', 'NATO decided.', 'It landed.'], test.pair_id),
        'rag': pd.Series(test.en.tolist(), test.pair_id),
    }
    scores, tests = compare_systems(test, terms, outputs, [('M4norm', 'rag')])
    assert scores.set_index('system').critical_errors_confirmed.to_dict() == {'M4norm': 2, 'rag': 0}
    row = tests.set_index('metric').loc['critical_error_rate_confirmed']
    assert row.p_value == 0.5
    assert row.change < 0
