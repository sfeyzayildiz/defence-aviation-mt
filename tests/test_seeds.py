import pandas as pd

from defence_mt.evaluate import load_config
from defence_mt.seeds import score, with_seed


def test_only_the_seed_changes():
    config = load_config()
    other = with_seed(config, 43)
    assert config['lora']['seed'] == 42
    assert other['lora'].pop('seed') == 43
    assert other['lora'] == {k: v for k, v in config['lora'].items() if k != 'seed'}


def test_every_run_gets_a_row_and_training_sentences_are_left_out():
    rows = pd.DataFrame(
        {
            'pair_id': ['1', '2'],
            'split': ['test', 'validation'],
            'tr': ['Uçuş emniyeti 60 kat arttı.', 'NATO karar aldı.'],
            'en': ['Flight safety rose 60 times.', 'NATO decided.'],
        }
    )
    contrast = pd.DataFrame(
        {'pair_id': ['1', '9'], 'split': ['test', 'train'], 'group': ['emniyet', 'emniyet']}
    )
    outputs = {
        'seed 42': pd.Series(['Flight security rose.', 'NATO decided.'], ['1', '2']),
        'seed 43': pd.Series(rows.en.tolist(), ['1', '2']),
    }
    table = score(rows, contrast, outputs, load_config()).set_index('run')
    assert table.test_errors_confirmed.to_dict() == {'seed 42': 1, 'seed 43': 0}
    assert table.emniyet_confused.to_dict() == {'seed 42': 1, 'seed 43': 0}
