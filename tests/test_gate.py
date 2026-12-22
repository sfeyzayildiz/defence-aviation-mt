import pandas as pd
import pytest

from defence_mt.gate import load_settings, main, prepare, review, review_table

SETTINGS = load_settings()


def flags(source, translation):
    return [(f.kind, f.text) for f in review(source, translation, SETTINGS).flags]


# ---------------------------------------------------------------- numbers, units, acronyms


def test_faithful_translation_has_no_flags():
    source = "İHA'lar 2025 yılında %15 daha uzun, 1.200 km menzile ulaştı."
    report = review(source, 'In 2025 UAVs reached a 15% longer range of 1,200 km.', SETTINGS)
    assert report.ok
    assert report.flags == ()


@pytest.mark.parametrize(
    ('source', 'translation', 'expected'),
    [
        ('Filoda 45 uçak var.', 'The fleet has 54 aircraft.', ('number', '45')),
        ('Yakıt %12 azaldı.', 'Fuel fell by 12 units.', ('percent', '12')),
        ('Menzil 10 km oldu.', 'The range was 10 miles.', ('unit', 'km')),
        ('Yeni İHA tanıtıldı.', 'The new vehicle was presented.', ('acronym', 'İHA')),
    ],
)
def test_lost_item_is_flagged(source, translation, expected):
    assert flags(source, translation) == [expected]


def test_glued_range_is_flagged_and_a_kept_one_is_not():
    source = '2015–2025 dönemi incelendi.'
    assert flags(source, 'The period 20152025 was examined.') == [
        ('number', '2015'),
        ('number', '2025'),
    ]
    assert flags(source, 'The period 2015—2025 was examined.') == []


@pytest.mark.parametrize('translation', ['', '   ', None])
def test_empty_translation_is_flagged_even_without_items(translation):
    assert flags('Uçak indi.', translation) == [('empty', '')]


# ---------------------------------------------------------------- emniyet -> security


@pytest.mark.parametrize(
    'translation',
    [
        'Flight security was assessed.',
        'The secure conduct of flights was assessed.',
        'The insecurity of flights was assessed.',
    ],
)
def test_emniyet_as_security_is_flagged(translation):
    assert flags('Uçuş emniyeti değerlendirildi.', translation) == [('term', 'emniyeti')]


@pytest.mark.parametrize(
    'translation',
    [
        'Flight safety was assessed.',
        'Unsafe flights were assessed.',
        'Flights were assessed.',  # the word is lost: outside the rule, see the module docstring
        'The safety and security of flights were assessed.',
    ],
)
def test_other_renderings_of_emniyet_are_not_flagged(translation):
    assert flags('Uçuş emniyeti değerlendirildi.', translation) == []


def test_turkish_capitals():
    # A word in capitals also counts as an acronym in critical.py, hence "in" and not "==".
    assert ('term', 'EMNİYET') in flags('EMNİYET kültürü', 'security culture')
    assert flags('Emniyetli uçuş', 'secure flight') == [('term', 'Emniyetli')]


def test_guvenlik_as_security_is_not_flagged():
    assert flags('Havalimanı güvenliği artırıldı.', 'Airport security was increased.') == []


def test_both_words_need_a_safety_word():
    source = 'Emniyet ve güvenlik birlikte ele alındı.'
    assert flags(source, 'Safety and security were addressed together.') == []
    assert flags(source, 'Security was addressed.') == [('term', 'Emniyet')]


@pytest.mark.parametrize(
    'source',
    [
        'Emniyet Genel Müdürlüğü açıklama yaptı.',
        'İlçe Emniyet Müdürlüğünün personeli katıldı.',
        'Emniyet teşkilatı kuruldu.',
        'Emniyet Hizmetleri Sınıfı incelendi.',
        'Kurumlar emniyet ve âsâyişi sağladı.',
        'Asayiş ve emniyetin sağlanması gerekir.',
        'Emniyet kemeri kontrol edildi.',
    ],
)
def test_police_public_order_and_seat_belts_are_skipped(source):
    assert flags(source, 'The security forces were present.') == []


def test_police_use_does_not_hide_a_safety_use():
    source = 'Emniyet Genel Müdürlüğü uçuş emniyetini inceledi.'
    assert flags(source, 'The police examined flight security.') == [('term', 'emniyetini')]


# ---------------------------------------------------------------- preparation, tables, CLI


def test_prepare_replaces_what_nllb_cannot_read():
    assert prepare('“Türkiye’nin 2015–2025 planı”', SETTINGS) == '"Türkiye\'nin 2015-2025 planı"'


def test_table_keeps_rows_and_columns():
    frame = pd.DataFrame(
        {
            'id': [7, 8, 9],
            'tr': ['Uçuş emniyeti arttı.', 'Uçuş emniyeti arttı.', '3 uçak indi.'],
            'en': ['Flight security rose.', 'Flight safety rose.', None],
        }
    )
    table = review_table(frame, SETTINGS)
    assert table.id.tolist() == [7, 8, 9]
    assert table.flagged.tolist() == [True, False, True]
    assert table.reasons[1] == ''
    assert 'flagged' not in frame.columns


def test_table_names_the_missing_column():
    with pytest.raises(ValueError, match='no column en'):
        review_table(pd.DataFrame({'tr': ['a']}), SETTINGS)


def test_cli_single_pair(capsys):
    assert main(['--source', 'Uçuş emniyeti', '--translation', 'flight safety']) == 0
    assert 'no flags' in capsys.readouterr().out
    assert main(['--source', 'Uçuş emniyeti', '--translation', 'flight security']) == 1
    assert 'term' in capsys.readouterr().out


def test_cli_file(tmp_path, capsys):
    source, out = tmp_path / 'pairs.csv', tmp_path / 'flags.csv'
    pd.DataFrame({'tr': ['3 uçak', '4 uçak'], 'en': ['3 aircraft', 'aircraft']}).to_csv(
        source, index=False
    )
    assert main(['--input', str(source), '--out', str(out)]) == 1
    assert '1 of 2' in capsys.readouterr().out
    assert pd.read_csv(out).flagged.tolist() == [False, True]


@pytest.mark.parametrize('arguments', [[], ['--source', 'a'], ['--input', 'no-such-file.csv']])
def test_cli_stops_on_bad_input(arguments):
    with pytest.raises(SystemExit) as stop:
        main(arguments)
    assert stop.value.code == 2
