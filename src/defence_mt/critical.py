"""Rule-based critical error check: numbers, percentages, units and acronyms of a Turkish
source must survive in its English translation.

The check is deliberately lenient, so that a flag points to a likely real error:

- Number formats are normalised: Turkish "1.200,5" and English "1,200.5" are the same value.
  A single separator followed by exactly three digits ("1.200", "1,200") is ambiguous, so
  both readings are kept and either one in the translation is enough.
- "%15", "% 15", "yüzde 15", "15%" and "15 percent" are the same percentage. In a range with
  one percent sign ("%10-15", "10-15%") both ends are percentages.
- A scale word turns a number into its full value: "2,5 milyar" needs 2.5 billion, written
  either as "2.5 billion" or "2,500,000,000".
- English number words (three, twenty, second, ...) count as numbers in the translation.
- A unit is checked only when it follows a number in the source (Mach anywhere).
- An acronym is present if it appears as is, without Turkish diacritics (İHA -> IHA) or as
  one of its English equivalents from the config (İHA -> UAV).

Only what the source contains is checked; numbers added by the translation are not.
"""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from functools import cache

GROUP_SPACES = '   '
NUMBER = re.compile(
    rf'(?<![\d])(?:\d{{1,3}}(?:[{GROUP_SPACES}]\d{{3}})+(?![\d.,]\d)|\d+(?:[.,]\d+)*)'
)

TR_LOWER = 'a-zçğıöşü'
TR_UPPER = 'A-ZÇĞİÖŞÜ'

# Turkish case and derivational endings allowed after a unit or scale word (metrelik, saatte,
# milyarlık). The word must end there, so "milletvekili" is not "mil".
TR_SUFFIX = (
    r"(?:['’]?(?:l[ıiuü]k|l[ıiuü]ğ[ıiuü]|l[ae]r\w*|d[ae]n?|t[ae]n?|y?[aeıiuü]|n[ıiuü]n|s[ıiuü]"
    r'|[ıiuü]n))?(?!\w)'
)
# "bin" takes front-vowel endings only, so "bina" (building) is not a thousand.
BIN_SUFFIX = r"(?:['’]?(?:lik|liğ[iü]|ler\w*|de|den|te|ten|ye|e|i|in))?(?!\w)"
SCALES = {
    'bin': 3,
    'milyon': 6,
    'milyar': 9,
    'trilyon': 12,
    'thousand': 3,
    'million': 6,
    'billion': 9,
    'trillion': 12,
}
SCALE = re.compile(
    r'[\s-]?(?:(bin)'
    + BIN_SUFFIX
    + r'|(milyon|milyar|trilyon)'
    + TR_SUFFIX
    + r'|(thousand|million|billion|trillion)s?(?!\w))',
    re.I,
)

PERCENT_BEFORE = re.compile(r'(?:%|yüzde)\s?$', re.I)
PERCENT_AFTER = re.compile(r'\s?(?:%|percent\b|per cent\b|percentage\b)', re.I)
RANGE_LINK = re.compile(r'\s?(?:[-–—]|to|and|ile|ila)\s?%?\s?$', re.I)

EN_NUMBER_WORDS = {
    word: value
    for value, words in enumerate(
        [
            ('zero',),
            ('one', 'first', 'single'),
            ('two', 'second', 'twice', 'double'),
            ('three', 'third', 'triple'),
            ('four', 'fourth'),
            ('five', 'fifth'),
            ('six', 'sixth'),
            ('seven', 'seventh'),
            ('eight', 'eighth'),
            ('nine', 'ninth'),
            ('ten', 'tenth'),
            ('eleven', 'eleventh'),
            ('twelve', 'twelfth'),
            ('thirteen', 'thirteenth'),
            ('fourteen', 'fourteenth'),
            ('fifteen', 'fifteenth'),
            ('sixteen', 'sixteenth'),
            ('seventeen', 'seventeenth'),
            ('eighteen', 'eighteenth'),
            ('nineteen', 'nineteenth'),
            ('twenty', 'twentieth'),
        ]
    )
    for word in words
}
EN_NUMBER_WORDS.update({'thirty': 30, 'forty': 40, 'fifty': 50, 'hundred': 100, 'half': 0.5})
NUMBER_WORD = re.compile(r'(?<![a-z])(' + '|'.join(EN_NUMBER_WORDS) + r')(?![a-z])', re.I)


@dataclass(frozen=True)
class Unit:
    name: str
    symbols: tuple = ()  # case-sensitive, after a number
    tr_words: tuple = ()  # source only, case-insensitive, Turkish suffixes allowed
    en_words: tuple = ()  # case-insensitive, plural allowed; anywhere in the translation
    prefix_symbols: tuple = ()  # currency signs written before the number


# Longer forms first: the source is matched against the first unit that fits.
UNITS = (
    Unit('km²', ('km²', 'km2'), ('kilometrekare',), ('square kilometre', 'square kilometer')),
    Unit('m²', ('m²', 'm2'), ('metrekare',), ('square metre', 'square meter')),
    Unit(
        'km/h',
        ('km/h', 'km/sa', 'kph'),
        ('kilometre/saat',),
        ('kilometres per hour', 'kilometers per hour', 'km per hour'),
    ),
    Unit('m/s', ('m/s', 'm/sn'), ('metre/saniye',), ('metres per second', 'meters per second')),
    Unit('kWh', ('kWh',), (), ('kilowatt-hour', 'kilowatt hour')),
    Unit('MWh', ('MWh',), (), ('megawatt-hour', 'megawatt hour')),
    Unit('nautical mile', ('NM', 'nmi'), ('deniz mili',), ('nautical mile',)),
    Unit('knot', ('kt', 'kn', 'kts'), ('knot',), ('knot',)),
    Unit('µm', ('µm', 'μm'), ('mikron', 'mikrometre'), ('micron', 'micrometre', 'micrometer')),
    Unit('mm', ('mm',), ('milimetre',), ('millimetre', 'millimeter')),
    Unit('cm', ('cm',), ('santimetre',), ('centimetre', 'centimeter')),
    Unit('km', ('km',), ('kilometre',), ('kilometre', 'kilometer')),
    Unit('m', ('m',), ('metre',), ('metre', 'meter')),
    Unit('ft', ('ft',), ('fit', 'feet'), ('feet', 'foot')),
    Unit('mile', (), ('mil',), ('mile',)),
    Unit('kg', ('kg',), ('kilogram',), ('kilogram', 'kilo')),
    Unit('ton', (), ('ton',), ('ton', 'tonne')),
    Unit('g', ('g',), ('gram',), ('gram', 'gramme')),
    Unit('GHz', ('GHz',), (), ('gigahertz',)),
    Unit('MHz', ('MHz',), (), ('megahertz',)),
    Unit('kHz', ('kHz',), (), ('kilohertz',)),
    Unit('Hz', ('Hz',), (), ('hertz',)),
    Unit('GW', ('GW',), (), ('gigawatt',)),
    Unit('MW', ('MW',), (), ('megawatt',)),
    Unit('kW', ('kW',), (), ('kilowatt',)),
    Unit('W', ('W',), (), ('watt',)),
    Unit('kV', ('kV',), (), ('kilovolt',)),
    Unit('V', ('V',), (), ('volt',)),
    Unit('kN', ('kN',), (), ('kilonewton',)),
    Unit('GPa', ('GPa',), (), ('gigapascal',)),
    Unit('MPa', ('MPa',), (), ('megapascal',)),
    Unit('kPa', ('kPa',), (), ('kilopascal',)),
    Unit('Pa', ('Pa',), (), ('pascal',)),
    Unit('bar', ('bar',), (), ('bar',)),
    Unit('psi', ('psi',), (), ('psi',)),
    Unit('°C', ('°C', '℃', '° C'), ('santigrat',), ('celsius', 'centigrade')),
    Unit('degree', ('°',), ('derece',), ('degree',)),
    Unit('dB', ('dBm', 'dBi', 'dB'), ('desibel',), ('decibel',)),
    Unit('Gbps', ('Gbps',), (), ()),
    Unit('Mbps', ('Mbps',), (), ()),
    Unit('TB', ('TB',), ('terabayt',), ('terabyte',)),
    Unit('GB', ('GB',), ('gigabayt',), ('gigabyte',)),
    Unit('MB', ('MB',), ('megabayt',), ('megabyte',)),
    Unit('second', ('sn', 'sec'), ('saniye',), ('second', 'sec')),
    Unit('minute', ('dk', 'min'), ('dakika',), ('minute', 'min')),
    Unit('hour', ('sa', 'h', 'hr'), ('saat',), ('hour', 'hr')),
    Unit('day', (), ('gün',), ('day',)),
    Unit('TRY', ('TL', '₺', 'TRY'), ('lira',), ('lira',), ('₺',)),
    Unit('USD', ('USD', '$'), ('dolar',), ('dollar',), ('$',)),
    Unit('EUR', ('EUR', '€'), ('avro', 'euro'), ('euro',), ('€',)),
)
# Unit symbols in capitals (TL, USD, GB) are checked as units, not again as acronyms.
UNIT_SYMBOLS = frozenset(s for u in UNITS for s in u.symbols if s.isupper())
MACH = re.compile(r'(?<![A-Za-z])Mach(?![a-z])')


def _letters_after(pattern):
    return pattern + r'(?![A-Za-zÇĞİÖŞÜçğıöşü])'


@cache
def _source_unit_patterns():
    """Regexes tried right after a number (and its scale word) in the source."""
    patterns = []
    for unit in UNITS:
        parts = [_letters_after(re.escape(s)) for s in unit.symbols]
        words = [re.escape(w) + TR_SUFFIX for w in unit.tr_words]
        words += [re.escape(w) + r'(?:s|es)?(?![a-z])' for w in unit.en_words if ' ' not in w]
        alternatives = '|'.join(parts)
        if words:
            alternatives += ('|' if alternatives else '') + '(?i:' + '|'.join(words) + ')'
        patterns.append((unit.name, re.compile(r'[\s-]?(?:' + alternatives + ')')))
    return patterns


@cache
def _target_unit_patterns():
    """A unit is present in the translation as a symbol after a digit or as a word anywhere."""
    scale = r'(?:\s?(?:thousand|million|billion|trillion)s?)?'
    patterns = {}
    for unit in UNITS:
        options = []
        if unit.symbols:
            symbols = '|'.join(re.escape(s) for s in unit.symbols)
            options.append(r'\d[\s-]?' + scale + r'\s?' + _letters_after('(?:' + symbols + ')'))
        if unit.prefix_symbols:  # currencies: the code or sign may stand on either side
            signs = '|'.join(re.escape(s) for s in unit.symbols)
            options.append(r'(?<![A-Za-z])(?:' + signs + r')(?![A-Za-z])')
        if unit.en_words:
            words = '|'.join(re.escape(w).replace(r'\ ', r'[\s-]') for w in unit.en_words)
            options.append(r'(?i:(?<![a-z])(?:' + words + r')(?:s|es)?(?![a-z]))')
        patterns[unit.name] = re.compile('|'.join(options))
    return patterns


def canonical_decimal(text):
    """'1200.50' -> '1200.5', '007' -> '7'."""
    return format(Decimal(text).normalize(), 'f')


def _grouped(groups):
    head = groups[0]
    return (
        1 <= len(head) <= 3
        and not (head.startswith('0') and len(head) > 1)
        and all(len(g) == 3 for g in groups[1:])
    )


def parse_number(raw):
    """All plausible values of a written number, as canonical decimal strings.

    Works for both Turkish (1.200,5) and English (1,200.5) conventions. Strings that are not
    numbers in either convention (section numbers such as 3.5.2) are kept literally.
    """
    raw = re.sub(f'[{GROUP_SPACES}]', '', raw)
    separators = re.findall(r'[.,]', raw)
    if not separators:
        return frozenset({canonical_decimal(raw)})
    if len(set(separators)) == 2:
        decimal_sep = '.' if raw.rfind('.') > raw.rfind(',') else ','
        thousands_sep = ',' if decimal_sep == '.' else '.'
        integer, fraction = raw.rsplit(decimal_sep, 1)
        groups = integer.split(thousands_sep)
        if thousands_sep in fraction or not _grouped(groups):
            return frozenset({raw})
        return frozenset({canonical_decimal(''.join(groups) + '.' + fraction)})
    groups = re.split(r'[.,]', raw)
    if len(groups) > 2:
        return (
            frozenset({canonical_decimal(''.join(groups))})
            if _grouped(groups)
            else frozenset({raw})
        )
    head, tail = groups
    decimal = canonical_decimal(f'{head}.{tail}')
    if len(tail) == 3 and _grouped(groups) and not head.startswith('0'):
        return frozenset({decimal, canonical_decimal(head + tail)})
    return frozenset({decimal})


def _scaled(values, exponent):
    scaled = set()
    for value in values:
        try:
            scaled.add(canonical_decimal(str(Decimal(value).scaleb(exponent))))
        except ArithmeticError:
            pass
    return frozenset(scaled)


@dataclass
class NumberMention:
    raw: str
    values: frozenset  # plain readings
    start: int
    end: int  # end of the number, or of its scale word
    percent: bool = False
    scaled: frozenset = frozenset()  # readings with the scale word applied
    unit: str | None = None


def find_numbers(text):
    """Numbers in a text with their percent, scale and unit context."""
    mentions = []
    for match in NUMBER.finditer(text):
        mention = NumberMention(match.group(), parse_number(match.group()), *match.span())
        before = text[max(0, mention.start - 8) : mention.start]
        mention.percent = bool(PERCENT_BEFORE.search(before)) or bool(
            PERCENT_AFTER.match(text, mention.end)
        )
        scale = SCALE.match(text, mention.end)
        if scale:
            word = _lower(next(g for g in scale.groups() if g))
            mention.scaled = _scaled(mention.values, SCALES[word])
            mention.end = scale.end()
        for name, pattern in _source_unit_patterns():
            if pattern.match(text, mention.end):
                mention.unit = name
                break
        if mention.unit is None:
            for unit in UNITS:
                if any(before.rstrip().endswith(s) for s in unit.prefix_symbols):
                    mention.unit = unit.name
        mentions.append(mention)
    # In a range with one percent sign both ends are percentages (%10-15, 10-15%).
    for left, right in zip(mentions, mentions[1:], strict=False):
        if (left.percent or right.percent) and RANGE_LINK.match(text[left.end : right.start]):
            left.percent = right.percent = True
    return mentions


def ascii_fold(text):
    text = text.replace('ı', 'i').replace('İ', 'I')
    return ''.join(c for c in unicodedata.normalize('NFKD', text) if not unicodedata.combining(c))


# A whole token of capitals and digits (NATO, İHA, CO2); mixed-case words such as XGBoost or
# ResNet50 are names, not acronyms. Apostrophe and hyphen end the token (NATO'nun, COVID-19).
ACRONYM = re.compile(rf'(?<!\w)([{TR_UPPER}][{TR_UPPER}0-9]+)(?!\w)')
ROMAN = re.compile(r'[IVXLCDM]+')


def find_acronyms(text, ignore=()):
    found = []
    for token in ACRONYM.findall(text):
        if sum(c.isalpha() for c in token) < 2:
            continue
        if ROMAN.fullmatch(token) or token in ignore or token in UNIT_SYMBOLS or token in found:
            continue
        found.append(token)
    return found


@dataclass(frozen=True)
class Item:
    """Something in the source that the translation must keep."""

    kind: str  # number, percent, unit, acronym
    text: str  # as written in the source
    accepted: frozenset  # values (numbers, percents) or forms (acronyms); empty for units


def source_items(text, acronym_map=None, ignore_acronyms=()):
    acronym_map = acronym_map or {}
    items = {}
    for mention in find_numbers(text):
        kind = 'percent' if mention.percent else 'number'
        accepted = mention.scaled or mention.values
        items.setdefault((kind, accepted), Item(kind, mention.raw, accepted))
        if mention.unit:
            items.setdefault(('unit', mention.unit), Item('unit', mention.unit, frozenset()))
    if MACH.search(text):
        items.setdefault(('unit', 'Mach'), Item('unit', 'Mach', frozenset()))
    for acronym in find_acronyms(text, ignore_acronyms):
        forms = {acronym, ascii_fold(acronym), *acronym_map.get(acronym, ())}
        items.setdefault(('acronym', acronym), Item('acronym', acronym, frozenset(forms)))
    return list(items.values())


@dataclass
class TargetProfile:
    text: str
    values: frozenset
    percents: frozenset


def _lower(word):
    """Lower case for the Turkish and English words matched here: "MİLYON" and "MILLION" both work.
    str.lower() alone turns "İ" into two characters."""
    return word.replace('İ', 'i').lower()


def target_profile(text):
    values, percents = set(), set()
    for mention in find_numbers(text):
        values |= mention.values | mention.scaled
        if mention.percent:
            percents |= mention.values
    for word in NUMBER_WORD.findall(text):
        values.add(canonical_decimal(str(EN_NUMBER_WORDS[_lower(word)])))
    return TargetProfile(text, frozenset(values), frozenset(percents))


def _acronym_form_present(form, text):
    if form.upper() == form:  # acronyms are matched case-sensitively (US vs us)
        pattern = r'(?<![A-Za-z])' + re.escape(form) + r"(?:s|es|['’]s)?(?![A-Za-z])"
        return re.search(pattern, text) is not None
    pattern = r'(?<![a-z])' + re.escape(form.casefold()) + r'(?:s|es)?(?![a-z])'
    return re.search(pattern, text.casefold()) is not None


def is_present(item, target):
    if item.kind == 'percent':
        return bool(item.accepted & target.percents)
    if item.kind == 'number':
        return bool(item.accepted & target.values)
    if item.kind == 'unit':
        if item.text == 'Mach':
            return MACH.search(target.text) is not None
        return _target_unit_patterns()[item.text].search(target.text) is not None
    return any(_acronym_form_present(form, target.text) for form in item.accepted)


KINDS = ('number', 'percent', 'unit', 'acronym')


def check(source, target, acronym_map=None, ignore_acronyms=()):
    """Source items missing from the target, by kind: {'number': ['1.200'], ...}."""
    profile = target_profile(target or '')
    missing = {kind: [] for kind in KINDS}
    for item in source_items(source, acronym_map, ignore_acronyms):
        if not is_present(item, profile):
            missing[item.kind].append(item.text)
    return missing


def check_against(source, targets, acronym_map=None, ignore_acronyms=()):
    """Items of one source checked against several targets (reference and hypotheses).

    Returns the source items and, per target, the set of item indexes that are present.
    """
    items = source_items(source, acronym_map, ignore_acronyms)
    present = {}
    for name, text in targets.items():
        profile = target_profile(text or '')
        present[name] = {i for i, item in enumerate(items) if is_present(item, profile)}
    return items, present
