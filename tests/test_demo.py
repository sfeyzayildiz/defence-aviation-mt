from defence_mt.demo import translate_checked
from defence_mt.gate import load_settings

SETTINGS = load_settings()


def test_only_a_flagged_sentence_gets_a_second_attempt():
    calls = []

    def beams(texts, count):
        calls.append((texts, count))
        if count == 1:
            return [['Flight security rose by 15%.'], ['The aircraft landed.']]
        return [['Flight security rose by 15%.', 'Flight safety rose by 15%.']]

    rows = translate_checked('Uçuş emniyeti %15 arttı. Uçak indi.', beams, SETTINGS, candidates=2)
    assert [r[1] for r in rows] == ['Flight safety rose by 15%.', 'The aircraft landed.']
    assert rows[0][2] == 'no flags'
    assert rows[0][3] == 'Flight security rose by 15%.'
    assert [count for _, count in calls] == [1, 2]


def test_open_flags_stay_visible():
    def beams(texts, count):
        return [['The speed rose.'] * count for _ in texts]

    row = translate_checked('Hız 60 km arttı.', beams, SETTINGS)[0]
    assert 'number "60" is not in the translation' in row[2]


def test_empty_text_needs_no_model():
    assert translate_checked(' \n ', None, SETTINGS) == []
