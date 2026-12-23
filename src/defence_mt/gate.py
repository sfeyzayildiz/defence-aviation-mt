"""Translation gate: checks a Turkish -> English translation without a reference and flags what a
person should look at before it is used.

    from defence_mt.gate import load_settings, prepare, review
    settings = load_settings()
    source = prepare(text, settings)        # punctuation NLLB cannot read, before translating
    report = review(text, translation, settings)
    report.ok, report.flags

Flags:
  empty                             the translation has no text
  number, percent, unit, acronym    in the source, missing from the translation (critical.py)
  term                              "emniyet" (safety) rendered only with security words

Turkish has two words where aviation English also has two: emniyet is safety (accidents) and
güvenlik is security (deliberate acts). The term rule fires when the source has "emniyet", the
translation has a security word and no safety word. "emniyet" also means the police and public
order; those uses are skipped (POLICE_SENSE).

Words written in capitals are read as acronyms, so headings in capitals raise false flags.

What the gate does not see: a wrong number next to the right one, added content, a sentence that
mixes safety and security words, "emniyet" dropped altogether, "güvenlik" rendered as safety, or
any other mistranslated word. No flag does not mean that the translation is correct.

Usage (exit code 1 if anything is flagged, 2 if the input cannot be read):
  python -m defence_mt.gate --source "Uçuş emniyeti %15 arttı." --translation "..."
  python -m defence_mt.gate --input pairs.csv --out flags.csv    columns tr, en by default
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from defence_mt import critical
from defence_mt.punctuation import normalise_text

ROOT = Path(__file__).resolve().parents[2]

EMNIYET = re.compile(r'\bemniyet\w*', re.I)
# Police (Emniyet Genel Müdürlüğü, emniyet teşkilatı), public order (emniyet ve asayiş) and seat
# belts (emniyet kemeri): "security" can be right here, or the word is not about safety at all.
POLICE_SENSE = re.compile(
    r'\bemniyet\s+(?:genel\s+müdür|müdür|teşkil[aâ]t|güç|mensup|personel|amir|hizmetleri\s+sınıf'
    r'|kemer)\w*'
    r'|\bemniyet\w*\s+ve\s+[aâ]s[aâ]yiş\w*'
    r'|\b[aâ]s[aâ]yiş\w*\s+ve\s+emniyet\w*',
    re.I,
)
SAFETY = re.compile(r'\b(?:un)?safe(?:ty|ly|r|st)?\b', re.I)
SECURITY = re.compile(r'\b(?:in)?secur(?:ity|e|ed|ely|ing)\b', re.I)


@dataclass(frozen=True)
class Settings:
    punctuation: dict
    acronyms: dict
    ignore_acronyms: tuple = ()


@dataclass(frozen=True)
class Flag:
    kind: str
    text: str  # the source item, as written in the source
    message: str


@dataclass(frozen=True)
class Report:
    flags: tuple

    @property
    def ok(self):
        return not self.flags


def load_settings(path=None):
    path = Path(path) if path else ROOT / 'configs' / 'default.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    rules = config['evaluate']['critical']
    return Settings(
        punctuation=config['punctuation']['map'],
        acronyms=rules['acronyms'],
        ignore_acronyms=tuple(rules['ignore_acronyms']),
    )


def prepare(source, settings):
    """The source as it should be given to an NLLB model, see punctuation.py."""
    return normalise_text(source, settings.punctuation)


def safety_as_security(source, translation):
    """The "emniyet" of the source if the translation only speaks of security, else None."""
    match = EMNIYET.search(POLICE_SENSE.sub(' ', source))
    if match and SECURITY.search(translation) and not SAFETY.search(translation):
        return match.group()
    return None


def review(source, translation, settings):
    source = normalise_text(source, settings.punctuation)
    translation = normalise_text(translation or '', settings.punctuation)
    if not translation.strip():
        return Report((Flag('empty', '', 'the translation is empty'),))
    flags = []
    missing = critical.check(source, translation, settings.acronyms, settings.ignore_acronyms)
    for kind, items in missing.items():
        flags += [Flag(kind, item, f'{kind} "{item}" is not in the translation') for item in items]
    word = safety_as_security(source, translation)
    if word:
        flags.append(Flag('term', word, f'"{word}" means safety, the translation says security'))
    return Report(tuple(flags))


def review_table(frame, settings, source='tr', translation='en'):
    """frame with two more columns: flagged, and the reasons joined with "; "."""
    absent = [c for c in (source, translation) if c not in frame.columns]
    if absent:
        raise ValueError(f'no column {", ".join(absent)}; found {", ".join(frame.columns)}')
    text = frame[[source, translation]].fillna('').astype(str)
    reports = [review(s, t, settings) for s, t in text.itertuples(index=False)]
    return frame.assign(
        flagged=[not r.ok for r in reports],
        reasons=['; '.join(f.message for f in r.flags) for r in reports],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--source', help='one Turkish sentence')
    parser.add_argument('--translation', help='its English translation')
    parser.add_argument('--input', type=Path, help='CSV file with one pair per row')
    parser.add_argument('--out', type=Path, help='where to write the CSV with the flags')
    parser.add_argument('--source-column', default='tr')
    parser.add_argument('--translation-column', default='en')
    parser.add_argument('--config', type=Path)
    args = parser.parse_args(argv)

    single = args.source is not None and args.translation is not None
    if single == (args.input is not None):
        parser.error('give either --source and --translation, or --input')
    settings = load_settings(args.config)

    if single:
        report = review(args.source, args.translation, settings)
        for flag in report.flags:
            print(f'{flag.kind}: {flag.message}')
        if report.ok:
            print('no flags')
        return int(not report.ok)

    try:
        table = review_table(
            pd.read_csv(args.input), settings, args.source_column, args.translation_column
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.out:
        table.to_csv(args.out, index=False)
    print(f'{int(table.flagged.sum())} of {len(table)} translations flagged')
    return int(table.flagged.any())


if __name__ == '__main__':
    sys.exit(main())
