from defence_mt.gate import load_settings
from defence_mt.retry import choose, retry

SETTINGS = load_settings()
SOURCE = 'Uçuş emniyeti %15 arttı.'
GOOD = 'Flight safety increased by 15%.'
WRONG_TERM = 'Flight security increased by 15%.'


def test_choose_takes_the_most_likely_clean_candidate():
    candidates = [WRONG_TERM, GOOD, 'Flight safety rose by 15%.']
    assert choose(SOURCE, WRONG_TERM, candidates, SETTINGS) == GOOD


def test_choose_keeps_the_first_text_when_nothing_is_better():
    assert choose(SOURCE, WRONG_TERM, ['Flight security grew by 15%.'], SETTINGS) == WRONG_TERM


def test_only_flagged_sentences_are_translated_again():
    asked = []

    def translate(texts):
        asked.extend(texts)
        return [[GOOD] for _ in texts]

    table = retry([SOURCE, SOURCE], [GOOD, WRONG_TERM], translate, SETTINGS)
    assert asked == [SOURCE]
    assert table.hyp.tolist() == [GOOD, GOOD]
    assert table.flags_before.tolist() == [0, 1]
    assert table.flags_after.tolist() == [0, 0]


def test_no_model_call_without_flags():
    def translate(texts):
        raise AssertionError('nothing is flagged')

    assert retry([SOURCE], [GOOD], translate, SETTINGS).hyp.tolist() == [GOOD]
