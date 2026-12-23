import pandas as pd
import pytest

from defence_mt import safety_set
from defence_mt.safety_set import article_interval, build, outcome, output_path, score, wording


def pairs(*rows):
    frame = pd.DataFrame(rows, columns=['tr', 'en', 'category'])
    return frame.assign(
        pair_id=[f'a{i}-0-0' for i in range(len(frame))],
        article_id=[f'a{i}' for i in range(len(frame))],
        split='test',
    )


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('Flight safety', 'safety'),
        ('A secure structure', 'security'),
        ('Safety and security', 'both'),
        ('Flights', 'neither'),
        ('Unsafe acts', 'safety'),
    ],
)
def test_wording(text, expected):
    assert wording(text) == expected


def test_build_keeps_only_clear_cases():
    result = build(
        pairs(
            ('Uçuş emniyeti arttı.', 'Flight safety rose.', 'aviation'),
            ('Uçuş emniyeti arttı.', 'Flight security rose.', 'aviation'),
            ('Emniyet ve güvenlik arttı.', 'Safety rose.', 'aviation'),
            ('Emniyet Genel Müdürlüğü', 'Road safety police', 'defence_security'),
            ('Havalimanı güvenliği arttı.', 'Airport security rose.', 'aviation'),
            ('Uçuş güvenliği arttı.', 'Flight safety rose.', 'aviation'),
            ('Ulusal güvenlik arttı.', 'National security rose.', 'defence_security'),
        )
    )
    assert dict(zip(result.pair_id, result.group, strict=True)) == {
        'a0-0-0': 'emniyet',
        'a4-0-0': 'guvenlik',
    }


def test_build_publishes_no_text():
    result = build(pairs(('Uçuş emniyeti arttı.', 'Flight safety rose.', 'aviation')))
    assert list(result.columns) == ['pair_id', 'article_id', 'category', 'split', 'group']


def test_outcome_depends_on_the_group():
    assert outcome('emniyet', 'flight security') == 'confused'
    assert outcome('guvenlik', 'flight security') == 'correct'
    assert outcome('guvenlik', 'flight safety') == 'confused'
    assert outcome('emniyet', 'flights') == 'neither'


def contrast_set():
    return pd.DataFrame(
        {
            'pair_id': ['1', '2', '3'],
            'article_id': ['x', 'x', 'y'],
            'group': ['emniyet', 'emniyet', 'guvenlik'],
        }
    )


def test_a_system_that_always_writes_safety_fails_the_second_group():
    table = score(contrast_set(), {'S': pd.Series('safety', index=['1', '2', '3'])})
    assert table.set_index('group').confusion_rate.to_dict() == {'emniyet': 0.0, 'guvenlik': 1.0}


def test_score_refuses_missing_outputs():
    with pytest.raises(ValueError, match='S: no output for 1'):
        score(contrast_set(), {'S': pd.Series('safety', index=['1', '2'])})


def test_interval_draws_articles():
    # One article holds every error: some samples miss it, some draw it more than once.
    low, high = article_interval([1, 1, 1, 0, 0, 0], ['a', 'a', 'a', 'b', 'c', 'd'])
    assert low == 0.0
    assert high > 0.5


def test_ollama_model_name_is_a_valid_file_name(tmp_path):
    assert output_path(tmp_path, 'translategemma:4b').name == 'translategemma-4b.parquet'


def test_prompt_has_two_blank_lines_before_the_text():
    assert safety_set.TRANSLATEGEMMA_PROMPT.format(text='Metin').endswith('English:\n\n\nMetin')


def test_published_set_has_both_groups_and_unique_ids():
    published = pd.read_csv(safety_set.SET_PATH)
    assert published.pair_id.is_unique
    assert set(published.group) == {'emniyet', 'guvenlik'}
