"""Report figures and tables from frozen outputs; nothing here runs a translation model.

Inputs: the evaluation outputs (eval/, predictions/, validation/, lora/, lora_norm/), the gold
reports and the DuckDB corpus. Figures go to <results>/figures (300 dpi PNG), tables to
<results>/tables (CSV + Markdown).

    python -m defence_mt.report all --results data/drive_outputs --db data/corpus.duckdb
    python -m defence_mt.report readme    docs/ablation.png and docs/results/ in English
"""

import argparse
import json
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from defence_mt import punctuation

MODELS = ['M1', 'M2', 'M2norm', 'M3', 'M4', 'M4norm']
ABLATION = ['M2', 'M2norm', 'M4', 'M4norm']
# One hue per base model; a normalised variant keeps its base hue and is hatched or hollow.
# Validated (dataviz validate_palette.js, light): adjacent pairs pass; M2/M4 pass all-pairs.
COLOURS = {'M1': '#257de0', 'M2': '#f47230', 'M3': '#00b894', 'M4': '#6a4ce2'}
# Figure themes. 'light' is the report look; 'dark' is for slides on a #0E1117 background.
# Model and category colours are the same in both.
THEMES = {
    'light': {
        'text': '#191919',
        'title': '#191919',
        'muted': '#666666',
        'grid': '#e5e5e5',
        'background': 'white',
        'confusion': ('#eef5fd', '#0b4a94'),
    },
    'dark': {
        'text': '#C9D1DC',
        'title': '#F2F4F7',
        'muted': '#8A94A6',
        'grid': '#1E2533',
        'background': '#0E1117',
        'confusion': ('#1A2130', '#257de0'),
    },
}
TEXT = '#191919'
TITLE = '#191919'
MUTED = '#666666'
GRID = '#e5e5e5'
BACKGROUND = 'white'
CONFUSION = ('#eef5fd', '#0b4a94')
CATEGORY_LABELS = {
    'aviation': 'Havacılık',
    'defence_security': 'Savunma ve güvenlik',
    'military_history': 'Askeri tarih',
}
CATEGORY_COLOURS = {
    'aviation': '#257de0',
    'defence_security': '#f47230',
    'military_history': '#00b894',
}
# Holm family: fixed before the ablation results were read.
HOLM_PAIRS = [('M2', 'M4'), ('M2', 'M2norm'), ('M4', 'M4norm'), ('M2', 'M4norm')]
# Differences given with article-level intervals. M2norm-M4norm is LoRA on normalised text.
ARTICLE_PAIRS = [*HOLM_PAIRS, ('M2norm', 'M4norm')]
CRITICAL_METRICS = {
    'critical_error_rate': 'tüm',
    'critical_error_rate_confirmed': 'doğrulanmış',
}
DPI = 300


def base_model(key):
    return key.removesuffix('norm')


def is_norm(key):
    return key.endswith('norm')


# ---------------------------------------------------------------- number formatting


def tr_number(value, decimals=0):
    """Turkish style: 12.430 and 37,66."""
    text = f'{value:,.{decimals}f}'
    return text.replace(',', '_').replace('.', ',').replace('_', '.')


def tr_percent(value, decimals=1):
    return f'%{tr_number(100 * value, decimals)}'


def tr_p(value):
    if value < 0.0001:
        return '< 0,0001'
    return tr_number(value, 4)


# ---------------------------------------------------------------- statistics


def holm(p_values):
    """Holm–Bonferroni step-down adjusted p-values (monotone, capped at 1), input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind='stable')
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def _find_pair(significance, metric, a, b):
    rows = significance[significance.metric == metric]
    hit = rows[(rows.system_a == a) & (rows.system_b == b)]
    flipped = False
    if hit.empty:
        hit, flipped = rows[(rows.system_a == b) & (rows.system_b == a)], True
    if len(hit) != 1:
        raise ValueError(f'significance.csv: expected one {metric} row for {a}–{b}')
    return hit.iloc[0], flipped


def mcnemar_holm(significance, pairs=HOLM_PAIRS, alpha=0.05):
    """McNemar rows of the Holm family with exact p recomputed from the discordant counts.

    significance.csv rounds p to four decimals (several are 0.0); the exact two-sided binomial
    p is recomputed from errors_only_a / errors_only_b so the correction uses full precision.
    Rows are oriented as given in `pairs` (A = first system).
    """
    rows = []
    for a, b in pairs:
        for metric, label in CRITICAL_METRICS.items():
            row, flipped = _find_pair(significance, metric, a, b)
            only_a, only_b = int(row.errors_only_a), int(row.errors_only_b)
            rate_a, rate_b = float(row.score_a), float(row.score_b)
            if flipped:
                only_a, only_b, rate_a, rate_b = only_b, only_a, rate_b, rate_a
            n = only_a + only_b
            p = binomtest(only_b, n, 0.5).pvalue if n else 1.0
            if abs(round(p, 4) - float(row.p_value)) > 1e-4:
                raise ValueError(f'{metric} {a}–{b}: recomputed p {p} != stored {row.p_value}')
            rows.append(
                {
                    'karşılaştırma': f'{a}–{b}',
                    'kritik hata': label,
                    'oran_a': rate_a,
                    'oran_b': rate_b,
                    'yalnız_a': only_a,
                    'yalnız_b': only_b,
                    'p': float(p),
                }
            )
    table = pd.DataFrame(rows)
    table['p_holm'] = holm(table.p)
    table['anlamlı'] = table.p < alpha
    table['anlamlı_holm'] = table.p_holm < alpha
    table['anlamlılığını_kaybetti'] = table['anlamlı'] & ~table['anlamlı_holm']
    return table


HOLM_COLUMNS_EN = {
    'karşılaştırma': 'comparison',
    'kritik hata': 'critical_errors',
    'oran_a': 'rate_a',
    'oran_b': 'rate_b',
    'yalnız_a': 'only_a',
    'yalnız_b': 'only_b',
    'anlamlı': 'significant',
    'anlamlı_holm': 'significant_holm',
    'anlamlılığını_kaybetti': 'lost_after_holm',
}


def mcnemar_markdown(table):
    lines = [
        '| Karşılaştırma (A–B) | Kritik hata | A | B | Yalnız A | Yalnız B | p | p (Holm) |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for _, r in table.iterrows():
        mark = ' †' if r['anlamlılığını_kaybetti'] else ''
        lines.append(
            f'| {r["karşılaştırma"]} | {r["kritik hata"]} | {tr_percent(r["oran_a"])} '
            f'| {tr_percent(r["oran_b"])} | {r["yalnız_a"]} | {r["yalnız_b"]} '
            f'| {tr_p(r["p"])} | {tr_p(r["p_holm"])}{mark} |'
        )
    lines += [
        '',
        f'Kesin çift yönlü McNemar testi, 878 çift; Holm düzeltmesi {len(table)} test üzerinde '
        '(aile sonuçlardan önce belirlendi). † Düzeltmeden önce anlamlı (p < 0,05), '
        'sonra anlamsız.',
    ]
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- speed table


def speed_markdown(speed):
    """Speed/memory table; models measured on a different GPU than the majority get a footnote."""
    common = speed.gpu.mode().iloc[0]
    lines = [
        '| Model | GPU | Yükleme (sn) | Çeviri (sn) | Cümle/sn | Ağırlık (MB) | Tepe bellek (MB) |',
        '|---|---|---|---|---|---|---|',
    ]
    others = []
    for r in speed.sort_values('model').itertuples(index=False):
        mark = ''
        if r.gpu != common:
            mark = '*'
            others.append(f'{r.model} {r.gpu}')
        lines.append(
            f'| {r.model}{mark} | {r.gpu} | {tr_number(r.load_seconds, 1)} '
            f'| {tr_number(r.translate_seconds, 1)} | {tr_number(r.sentences_per_second, 1)} '
            f'| {tr_number(r.weights_gpu_mb)} | {tr_number(r.peak_gpu_mb)} |'
        )
    lines.append('')
    lines.append(
        f'{tr_number(speed.sentences.max())} test adayı, beam '
        f'{speed.num_beams.max()}, batch {speed.batch_size.max()}, {speed.dtype.iloc[0]}.'
    )
    if others:
        names = ', '.join(others)
        lines.append(
            f'\\* {names} üzerinde ölçüldü; diğer modeller {common} üzerinde. '
            'Hız ve yükleme süreleri bu nedenle doğrudan karşılaştırılamaz.'
        )
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- error examples

ERROR_KINDS = {
    'acronym': 'Kısaltma',
    'number': 'Sayı',
    'possessive': 'İyelik eki',
    'range': 'Rakam aralığı',
    'dash': 'Uzun tire',
}
EXAMPLE_MODELS = ['M2', 'M4', 'M4norm']


def _missing_kinds(text):
    if not isinstance(text, str) or not text:
        return set()
    return {part.split(':')[0].strip() for part in text.split(';')}


def _glued(source, hypothesis):
    return any(
        re.search(rf'(?<!\d){low}{high}(?!\d)', hypothesis)
        for low, high in punctuation.DIGIT_RANGE.findall(source)
    )


def error_candidates(frames, dash='—'):
    """Pair ids per error kind, each by a fixed rule on the test segments.

    acronym: M4 misses a confirmed acronym and M2 does not; number: M4 misses a confirmed
    number or percentage and M4norm does not (sources with a dash range are the range row);
    possessive: the reference has 's, M2 keeps it and M4 drops it; range: a source dash range
    written as one number by M2 or M4; dash: the source has an em dash and the M2 or M4 output
    has a double space where it was dropped.
    """
    columns = ['pair_id', 'critical_missing_confirmed', 'hyp']
    joined = (
        frames['M2'][['pair_id', 'tr', 'en', *columns[1:]]]
        .merge(frames['M4'][columns], on='pair_id', suffixes=('_M2', '_M4'), validate='1:1')
        .merge(
            frames['M4norm'][columns].add_suffix('_M4norm'),
            left_on='pair_id',
            right_on='pair_id_M4norm',
            validate='1:1',
        )
    )
    kinds = {
        key: joined[f'critical_missing_confirmed_{key}'].map(_missing_kinds)
        for key in ('M2', 'M4', 'M4norm')
    }
    numeric = {'number', 'percent'}
    has_range = joined.tr.map(lambda t: bool(punctuation.DIGIT_RANGE.search(t)))
    rules = {
        'acronym': kinds['M4'].map(lambda k: 'acronym' in k)
        & ~kinds['M2'].map(lambda k: 'acronym' in k),
        'number': kinds['M4'].map(lambda k: bool(k & numeric))
        & ~kinds['M4norm'].map(lambda k: bool(k & numeric))
        & ~has_range,
        'possessive': joined.en.str.contains(punctuation.POSSESSIVE)
        & joined.hyp_M2.str.contains(punctuation.POSSESSIVE)
        & ~joined.hyp_M4.str.contains(punctuation.POSSESSIVE),
        'range': [
            _glued(t, a) or _glued(t, b)
            for t, a, b in zip(joined.tr, joined.hyp_M2, joined.hyp_M4, strict=True)
        ],
        'dash': joined.tr.str.contains(dash, regex=False)
        & (joined.hyp_M2.str.contains('  ') | joined.hyp_M4.str.contains('  ')),
    }
    return {
        kind: joined.loc[np.asarray(mask, dtype=bool), 'pair_id'] for kind, mask in rules.items()
    }


def error_examples(frames, per_kind=2, dash='—'):
    """Shortest sources first (readable in a table); ties broken by pair_id."""
    rows = []
    lookup = {k: f.set_index('pair_id') for k, f in frames.items()}
    for kind, ids in error_candidates(frames, dash).items():
        chosen = (
            lookup['M2']
            .loc[ids, ['tr']]
            .assign(length=lambda f: f.tr.str.len())
            .reset_index()
            .sort_values(['length', 'pair_id'])
            .head(per_kind)
        )
        for pair_id in chosen.pair_id:
            row = {
                'tür': ERROR_KINDS[kind],
                'pair_id': pair_id,
                'kaynak': lookup['M2'].at[pair_id, 'tr'],
                'referans': lookup['M2'].at[pair_id, 'en'],
            }
            for key in EXAMPLE_MODELS:
                row[key] = lookup[key].at[pair_id, 'hyp']
            rows.append(row)
    return pd.DataFrame(rows)


def examples_markdown(table):
    def cell(text):
        return str(text).replace('|', '\\|').replace('\n', ' ')

    lines = [
        '| Tür | Kaynak | Referans | M2 | M4 | M4norm |',
        '|---|---|---|---|---|---|',
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f'| {r.tür} | {cell(r.kaynak)} | {cell(r.referans)} | {cell(r.M2)} '
            f'| {cell(r.M4)} | {cell(r.M4norm)} |'
        )
    lines += [
        '',
        'Seçim kuralı (her türde en kısa kaynaklı 1–2 test çifti): kısaltma = M4 doğrulanmış '
        'kısaltmayı kaçırıyor, M2 kaçırmıyor; sayı = M4 doğrulanmış sayı/yüzdeyi kaçırıyor, '
        'M4norm kaçırmıyor (rakam aralıklı kaynaklar hariç); iyelik = '
        "referansta 's var, M2 koruyor, M4 düşürüyor; rakam aralığı = kaynaktaki tireli aralık "
        'M2 ya da M4 çıktısında tek sayı; uzun tire = kaynakta — var, M2 ya da M4 onu silip '
        'çift boşluk bırakmış (çift boşluk tabloda görünmeyebilir).',
    ]
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- loading


def read_segments(results_dir, models=MODELS):
    eval_dir = Path(results_dir) / 'eval'
    return {k: pd.read_csv(eval_dir / k / 'segments.csv') for k in models}


def parse_interval(text):
    low, high = str(text).split('–')
    return float(low), float(high)


def system_intervals(significance, metric):
    """Each system's 95% interval for `metric`, taken from any row that contains it."""
    rows = significance[significance.metric == metric]
    out = {}
    for r in rows.itertuples(index=False):
        out.setdefault(r.system_a, parse_interval(r.ci95_a))
        out.setdefault(r.system_b, parse_interval(r.ci95_b))
    return out


# ---------------------------------------------------------------- figures


def set_theme(name):
    """Switch the module colours to THEMES[name]; returns the previous theme name."""
    global TEXT, TITLE, MUTED, GRID, BACKGROUND, CONFUSION
    previous = next(k for k, t in THEMES.items() if t['background'] == BACKGROUND)
    t = THEMES[name]
    TEXT, TITLE, MUTED, GRID = t['text'], t['title'], t['muted'], t['grid']
    BACKGROUND, CONFUSION = t['background'], t['confusion']
    return previous


@contextmanager
def theme(name):
    previous = set_theme(name)
    try:
        yield
    finally:
        set_theme(previous)


def _plt():
    import matplotlib

    # Headless PNG output. A notebook's inline backend is kept: switching away from it and back
    # stops the notebook's own later plt.show() calls from drawing.
    if 'inline' not in matplotlib.get_backend():
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 9,
            'axes.edgecolor': MUTED,
            'axes.labelcolor': TEXT,
            'axes.titlesize': 10,
            'axes.titleweight': 'bold',
            'axes.spines.top': False,
            'axes.spines.right': False,
            'xtick.color': MUTED,
            'ytick.color': MUTED,
            'text.color': TEXT,
            'axes.titlecolor': TITLE,
            'figure.facecolor': BACKGROUND,
            'axes.facecolor': BACKGROUND,
            'legend.frameon': False,
            'hatch.color': 'white',
            'hatch.linewidth': 1.2,
        }
    )
    return plt


def _bar_style(key):
    return {
        'facecolor': COLOURS[base_model(key)],
        'hatch': '///' if is_norm(key) else None,
        'edgecolor': BACKGROUND,
        'linewidth': 1,
    }


def _tr_axis(ax, axis='y', decimals=0, percent=False):
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    def fmt(value, _):
        return tr_percent(value, decimals) if percent else tr_number(value, decimals)

    target = getattr(ax, f'{axis}axis')
    # 1-2-5 steps only, so no tick (e.g. 32.5) is rounded into a misleading label.
    target.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    target.set_major_formatter(FuncFormatter(fmt))


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor=BACKGROUND)
    return path


def figure_funnel(con, out):
    plt = _plt()
    funnel = dict(con.execute('SELECT step, n FROM gold_alignment_funnel').fetchall())
    splits = dict(
        con.execute('SELECT split, count(*) FROM gold_sentence_pairs GROUP BY split').fetchall()
    )
    steps = [
        ('TR cümle (dil/uzunluk filtresi sonrası)', funnel['kept_tr']),
        ('EN cümle (dil/uzunluk filtresi sonrası)', funnel['kept_en']),
        ('Olası en fazla çift (makale başına min(TR, EN))', funnel['pair_upper_bound']),
        ('Karşılıklı en yakın komşu (LaBSE)', funnel['mutual_nn_candidates']),
        ('Uzunluk oranı 0,4–2,5', funnel['length_ratio_ok']),
        ('Benzerlik eşiği ≥ 0,78', funnel['above_threshold']),
    ]
    if sum(splits.values()) != funnel['above_threshold']:
        raise ValueError('split counts do not add up to the pairs above the threshold')
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(steps))[::-1] + 1
    ax.barh(y, [n for _, n in steps], color=COLOURS['M1'], height=0.62)
    for yi, (_, n) in zip(y, steps, strict=True):
        ax.text(n + 120, yi, tr_number(n), va='center', fontsize=8)
    left = 0
    shades = ['#0b4a94', '#257de0', '#8fbdf0']
    for key, shade in zip(['train', 'validation', 'test'], shades, strict=True):
        n = splits[key]
        ax.barh(0, n, left=left, color=shade, height=0.62, edgecolor=BACKGROUND, linewidth=2)
        left += n
    ax.text(
        splits['train'] / 2,
        0,
        f'Eğitim {tr_number(splits["train"])}',
        ha='center',
        va='center',
        fontsize=8,
        color='white',
    )
    ax.text(
        left + 120,
        0,
        f'Doğrulama {tr_number(splits["validation"])} · Test {tr_number(splits["test"])}',
        va='center',
        fontsize=8,
    )
    ax.set_yticks([*y, 0], [s for s, _ in steps] + ['Bölmeler (makale düzeyinde)'])
    ax.set_xlabel('Cümle / cümle çifti sayısı')
    _tr_axis(ax, 'x')
    ax.set_xlim(0, max(n for _, n in steps) * 1.1)
    ax.set_title('Veri hunisi: özet cümlelerinden paralel çiftlere', loc='left')
    ax.grid(axis='x', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return _save(fig, out / 'veri_hunisi.png')


def figure_confusion(report, out):
    plt = _plt()
    ev = report['evaluation']
    cm = ev['confusion_matrix']
    matrix = np.array([[cm['tp'], cm['fn']], [cm['fp'], cm['tn']]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list('blue', list(CONFUSION))
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    for (i, j), n in np.ndenumerate(matrix):
        colour = 'white' if n > matrix.max() / 2 else TEXT
        ax.text(j, i, str(n), ha='center', va='center', fontsize=14, color=colour)
    ax.set_xticks([0, 1], ['Kabul\n(≥ eşik)', 'Ret\n(< eşik)'])
    ax.set_yticks([0, 1], ['Doğru çift', 'Yanlış çift'])
    ax.set_xlabel(f'Hizalama kararı (eşik {tr_number(report["threshold"], 2)})')
    ax.set_ylabel('İnsan etiketi')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(
        f'Rastgele {ev["labelled"]} çift: kesinlik {tr_number(ev["precision"], 3)}, '
        f'duyarlılık {tr_number(ev["recall"], 3)}, F1 {tr_number(ev["f1"], 3)}',
        loc='left',
        fontsize=9,
    )
    return _save(fig, out / 'hizalama_karmasiklik_matrisi.png')


def figure_loss(logs, out, window=25):
    """logs: {'M4': loss_log frame, 'M4norm': ...}; train loss as a rolling mean."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    styles = {'M4': '-', 'M4norm': '--'}
    for key, log in logs.items():
        colour = COLOURS[base_model(key)]
        train = log[log.kind == 'train'].sort_values('step')
        val = log[log.kind == 'validation'].sort_values('step')
        smooth = train.loss.rolling(window, min_periods=1).mean()
        ax.plot(train.step, smooth, styles[key], color=colour, linewidth=1.5, alpha=0.55)
        ax.plot(
            val.step,
            val.loss,
            styles[key],
            color=colour,
            linewidth=2,
            marker='o',
            markersize=6,
            markerfacecolor=BACKGROUND if is_norm(key) else colour,
            markeredgewidth=1.5,
        )
        last = val.iloc[-1]
        ax.annotate(
            f'{key} doğrulama {tr_number(last.loss, 3)}',
            (last.step, last.loss),
            xytext=(6, -12 if is_norm(key) else 6),
            textcoords='offset points',
            fontsize=8,
        )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=COLOURS['M4'], linestyle='-', label='M4'),
        Line2D([], [], color=COLOURS['M4'], linestyle='--', label='M4norm'),
        Line2D([], [], color=MUTED, alpha=0.55, label=f'Eğitim kaybı ({window} adım ort.)'),
        Line2D([], [], color=MUTED, marker='o', linewidth=2, label='Doğrulama kaybı (epoch)'),
    ]
    ax.legend(handles=handles, loc='upper right', fontsize=8)
    lowest = min(log.loc[log.kind == 'validation', 'loss'].min() for log in logs.values())
    ax.set_ylim(bottom=lowest - 0.04)
    ax.set_xlabel('Eğitim adımı')
    ax.set_ylabel('Çapraz entropi kaybı')
    _tr_axis(ax, 'y', 2)
    _tr_axis(ax, 'x')
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_title('LoRA eğitim ve doğrulama kaybı: M4 ve M4norm', loc='left')
    fig.text(
        0.01,
        -0.03,
        'Not: M4norm doğrulama kaybı noktalaması normalleştirilmiş hedeflerle hesaplandı; '
        'M4 ile mutlak düzeyi doğrudan karşılaştırılamaz.',
        fontsize=7,
        color=MUTED,
    )
    return _save(fig, out / 'lora_kayip_M4_M4norm.png')


def _marker(ax, x, y, key, size=7, marker='o', **kwargs):
    colour = COLOURS[base_model(key)]
    ax.plot(
        x,
        y,
        marker=marker,
        linestyle='',
        markersize=size,
        markeredgewidth=1.8,
        color=colour,
        markerfacecolor=BACKGROUND if is_norm(key) else colour,
        zorder=3,
        **kwargs,
    )


def figure_models(summary, significance, out):
    """Point estimate with the system's 95% bootstrap interval; truncated axes are honest here."""
    plt = _plt()
    summary = summary.set_index('model').loc[MODELS]
    panels = [('BLEU', 'BLEU', 1), ('chrF++', 'chrF2++', 1), ('COMET', 'COMET', 3)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, (column, metric, decimals) in zip(axes, panels, strict=True):
        ci = system_intervals(significance, metric)
        for yi, key in zip(y, MODELS, strict=True):
            value = float(summary.at[key, column])
            low, high = ci[key]
            ax.plot([low, high], [yi, yi], color=COLOURS[base_model(key)], linewidth=2, zorder=2)
            _marker(ax, value, yi, key)
            ax.annotate(
                tr_number(value, decimals),
                (high, yi),
                xytext=(5, 0),
                textcoords='offset points',
                va='center',
                fontsize=7.5,
            )
        lows = [ci[k][0] for k in MODELS]
        highs = [ci[k][1] for k in MODELS]
        span = max(highs) - min(lows)
        ax.set_xlim(min(lows) - span * 0.05, max(highs) + span * 0.18)
        ax.set_title(column, loc='left')
        _tr_axis(ax, 'x', 2 if column == 'COMET' else 0)
        ax.grid(axis='x', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(y, MODELS)
    fig.suptitle(
        'Model karşılaştırması: 878 test çifti (nokta: puan, çizgi: %95 bootstrap GA)',
        x=0.01,
        ha='left',
        fontweight='bold',
    )
    fig.text(
        0.01,
        -0.02,
        'İçi boş işaret: noktalaması normalleştirilmiş varyant (M2norm, M4norm). '
        'Eksenler sıfırdan başlamaz.',
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out / 'model_karsilastirma.png')


def figure_categories(by_category, out):
    """Per model: aviation and defence/security scores joined by a line (dumbbell)."""
    plt = _plt()
    categories = {'aviation': 'o', 'defence_security': 'D'}
    frame = by_category[by_category.category.isin(categories)]
    pairs = frame.drop_duplicates('category').set_index('category').pairs
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, metric in zip(axes, ['BLEU', 'chrF++', 'COMET'], strict=True):
        pivot = frame.pivot(index='model', columns='category', values=metric).loc[MODELS]
        for yi, key in zip(y, MODELS, strict=True):
            a, d = pivot.at[key, 'aviation'], pivot.at[key, 'defence_security']
            ax.plot([a, d], [yi, yi], color=GRID, linewidth=2.5, zorder=1)
            for category, marker in categories.items():
                _marker(ax, pivot.at[key, category], yi, key, size=6.5, marker=marker)
        values = pivot.to_numpy()
        span = values.max() - values.min()
        ax.set_xlim(values.min() - span * 0.08, values.max() + span * 0.08)
        ax.set_title(metric, loc='left')
        _tr_axis(ax, 'x', 2 if metric == 'COMET' else 0)
        ax.grid(axis='x', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(y, MODELS)
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            marker=m,
            linestyle='',
            color=MUTED,
            label=f'{CATEGORY_LABELS[c]} (n = {tr_number(pairs[c])})',
        )
        for c, m in categories.items()
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=8)
    fig.suptitle(
        'Kategori sonuçları (askeri tarih yalnız genel skorda)',
        x=0.01,
        ha='left',
        fontweight='bold',
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return _save(fig, out / 'kategori_sonuclari.png')


def _legend_models(fig, keys=MODELS):
    from matplotlib.patches import Patch

    handles = [Patch(label=k, **_bar_style(k)) for k in keys]
    fig.legend(handles=handles, loc='lower center', ncol=len(keys), fontsize=8)


def wilson_interval(errors, n, level=0.95):
    """Wilson score interval of the proportion errors / n."""
    ci = binomtest(int(errors), int(n)).proportion_ci(confidence_level=level, method='wilson')
    return ci.low, ci.high


ABLATION_TEXT = {
    'tr': {
        'file': 'ablasyon_2x2.png',
        'title': '2×2 ablasyon: LoRA × noktalama normalleştirmesi',
        'x': 'Doğrulanmış kritik hata oranı (%, düşük daha iyi)',
        'y': 'BLEU (yüksek daha iyi)',
        'normalised': 'normalleştirme',
        'best': '↖ en iyi',
        'note': 'Dolu daire: ham noktalama; içi boş: normalleştirilmiş. Düz ok LoRA, kesikli ok '
        'normalleştirme etkisi. 878 test çifti.\nÇubuklar %95 GA: BLEU için sacreBLEU eşli '
        'bootstrap (1.000 örnek), kritik hata için Wilson aralığı.',
    },
    'en': {
        'file': 'ablation.png',
        'title': '2×2 ablation: LoRA × punctuation normalisation',
        'x': 'Confirmed critical error rate (%, lower is better)',
        'y': 'BLEU (higher is better)',
        'normalised': 'normalisation',
        'best': '↖ best',
        'note': 'Filled: raw punctuation, hollow: normalised. Solid arrow: LoRA, dashed arrow: '
        'normalisation. 878 test pairs.\nBars are 95% intervals: sacreBLEU paired bootstrap '
        '(1,000 samples) for BLEU, Wilson for the error rate.\nM4norm was trained again on '
        'normalised text, so M4 → M4norm is not the input change alone.',
    },
}


def figure_ablation(summary, significance, out, language='tr'):
    """BLEU against confirmed critical errors, each with its 95% interval: BLEU from the
    sacreBLEU paired bootstrap (significance.csv), the error rate as a Wilson interval."""
    plt = _plt()
    words = ABLATION_TEXT[language]
    s = summary.set_index('model').loc[ABLATION]
    x = 100 * s.critical_error_rate_confirmed
    y = s.BLEU
    bleu_ci = system_intervals(significance, 'BLEU')
    # Rates are stored to 4 decimals; with 878 pairs that still gives the exact error count.
    errors = (s.critical_error_rate_confirmed * s.pairs).round().astype(int)
    rate_ci = {k: wilson_interval(errors[k], s.pairs[k]) for k in ABLATION}
    x_lo = {k: 100 * rate_ci[k][0] for k in ABLATION}
    x_hi = {k: 100 * rate_ci[k][1] for k in ABLATION}
    y_lo = {k: bleu_ci[k][0] for k in ABLATION}
    y_hi = {k: bleu_ci[k][1] for k in ABLATION}
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    arrows = [
        ('M2', 'M4', 'LoRA', '-'),
        ('M2norm', 'M4norm', 'LoRA', '-'),
        ('M2', 'M2norm', words['normalised'], '--'),
        ('M4', 'M4norm', words['normalised'], '--'),
    ]
    for a, b, label, style in arrows:
        ax.annotate(
            '',
            xy=(x[b], y[b]),
            xytext=(x[a], y[a]),
            arrowprops={
                'arrowstyle': '-|>',
                'color': MUTED,
                'linestyle': style,
                'linewidth': 1.2,
                'shrinkA': 9,
                'shrinkB': 9,
                'mutation_scale': 12,
            },
        )
        horizontal = label != 'LoRA'
        # LoRA labels sit left of the arrow and past its middle, clear of the error bars.
        share = 0.5 if horizontal else 0.6
        mx, my = x[a] + share * (x[b] - x[a]), y[a] + share * (y[b] - y[a])
        ax.annotate(
            label,
            (mx, my),
            xytext=(0, 5) if horizontal else (-6, 0),
            textcoords='offset points',
            fontsize=7,
            color=MUTED,
            ha='center' if horizontal else 'right',
            va='bottom' if horizontal else 'center',
        )
    for key in ABLATION:
        rate = tr_percent(x[key] / 100) if language == 'tr' else f'{x[key]:.1f}%'
        bleu = tr_number(y[key], 2) if language == 'tr' else f'{y[key]:.2f}'
        colour = COLOURS[base_model(key)]
        ax.errorbar(
            x[key],
            y[key],
            xerr=[[x[key] - x_lo[key]], [x_hi[key] - x[key]]],
            yerr=[[y[key] - y_lo[key]], [y_hi[key] - y[key]]],
            fmt='none',
            ecolor=colour,
            elinewidth=1,
            capsize=2.5,
            alpha=0.6,
            zorder=2,
        )
        ax.scatter(
            x[key],
            y[key],
            s=90,
            color=BACKGROUND if is_norm(key) else colour,
            edgecolor=colour,
            linewidth=2,
            zorder=3,
        )
        ax.annotate(
            f'{key}\n{rate} · {bleu}',
            (x[key], y[key]),
            xytext=(8, -4),
            textcoords='offset points',
            fontsize=8,
            va='top',
        )
    ax.set_xlabel(words['x'])
    ax.set_ylabel(words['y'])
    for axis in 'xy':
        _tr_axis(ax, axis, 1)
        if language == 'en':
            getattr(ax, f'{axis}axis').set_major_formatter('{x:.1f}')
    left, right = min(x_lo.values()), max(x_hi.values())
    low, high = min(y_lo.values()), max(y_hi.values())
    xr, yr = right - left, high - low
    ax.set_xlim(left - xr * 0.08, right + xr * 0.3)
    ax.set_ylim(low - yr * 0.12, high + yr * 0.12)
    ax.text(0.02, 0.97, words['best'], transform=ax.transAxes, fontsize=7, color=MUTED, va='top')
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(words['title'], loc='left')
    fig.text(
        0.01,
        0.0,
        words['note'],
        fontsize=7,
        color=MUTED,
        va='top',
    )
    return _save(fig, out / words['file'])


def figure_possessive(test, validation, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, (frame, label) in zip(axes, [(test, 'Test'), (validation, 'Doğrulama')], strict=True):
        f = frame.set_index('model').loc[ABLATION]
        n = int(f.references_with_possessive.iloc[0])
        x = np.arange(len(ABLATION))
        for xi, key in zip(x, ABLATION, strict=True):
            rate = f.possessive_rate[key]
            ax.bar(xi, rate, width=0.68, **_bar_style(key))
            ax.text(
                xi,
                rate + 0.015,
                f'{tr_percent(rate, 0)}\n({int(f.possessive_kept[key])}/{n})',
                ha='center',
                va='bottom',
                fontsize=7,
            )
        ax.set_xticks(x, ABLATION)
        ax.set_title(f"{label} (referansta 's olan {n} cümle)", loc='left', fontsize=9)
        ax.set_ylim(0, 0.85)
        _tr_axis(ax, 'y', 0, percent=True)
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("İyelik ekini ('s) koruyan çıktı oranı")
    fig.suptitle('İyelik eki koruma oranı', x=0.01, ha='left', fontweight='bold', color=TITLE)
    _legend_models(fig, ABLATION)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    return _save(fig, out / 'iyelik_koruma.png')


GOLD_PARQUET = {
    'gold_sentences': 'sentences.parquet',
    'gold_alignment_candidates': 'alignment_candidates.parquet',
    'gold_sentence_pairs': 'sentence_pairs.parquet',
    'gold_glossary': 'glossary.parquet',
}
# The funnel steps figure_funnel reads, as sql/gold.sql computes them.
FUNNEL_SQL = """
CREATE VIEW gold_alignment_funnel AS
SELECT 'kept_tr' AS step, count_if(side = 'tr' AND status = 'ok') AS n FROM gold_sentences
UNION ALL SELECT 'kept_en', count_if(side = 'en' AND status = 'ok') FROM gold_sentences
UNION ALL SELECT 'pair_upper_bound', sum(max_pairs) FROM (
    SELECT least(count_if(side = 'tr'), count_if(side = 'en')) AS max_pairs
    FROM gold_sentences WHERE status = 'ok' GROUP BY article_id
)
UNION ALL SELECT 'mutual_nn_candidates', count(*) FROM gold_alignment_candidates
UNION ALL SELECT 'length_ratio_ok', count_if(length_ratio BETWEEN $low AND $high)
    FROM gold_alignment_candidates
UNION ALL SELECT 'above_threshold', count(*) FROM gold_sentence_pairs
"""


def gold_connection(data_dir, length_ratio=(0.4, 2.5)):
    """In-memory DuckDB over the gold parquet files (the Colab data folder has no corpus.duckdb),
    with the tables figure_funnel and tsne_terms read."""
    import duckdb

    data_dir = Path(data_dir)
    con = duckdb.connect()
    for table, name in GOLD_PARQUET.items():
        path = str(data_dir / name).replace("'", "''")
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{path}')")
    low, high = (float(x) for x in length_ratio)
    # Prepared parameters are not allowed in a view, so the bounds are inlined as numbers.
    con.execute(FUNNEL_SQL.replace('$low', repr(low)).replace('$high', repr(high)))
    return con


# Label-only: place and state names in the t-SNE term set that configs/generic_terms.yaml does
# not list. They keep their points; only their labels are left out, so the labelled terms are
# domain terms. Term accuracy does not read this list.
TSNE_UNLABELLED_NAMES = frozenset(
    {
        'abd',
        'afganistan',
        'almanya',
        'asya-pasifik',
        'avrupa birliği',
        'birleşik krallık',
        'doğu akdeniz',
        'filistin',
        'iran',
        'israil',
        'japonya',
        'karadeniz',
        'orta doğu',
        'osmanlı devleti',
        'rusya federasyonu',
        'somali',
        'suriye',
        'türk devletleri teşkilatı',
        'ukrayna',
    }
)


def tsne_unlabelled(generic_terms_path):
    """tr_keys whose t-SNE label is left out: the frozen generic list plus place/state names."""
    from defence_mt.terms import load_generic_terms

    return load_generic_terms(generic_terms_path) | TSNE_UNLABELLED_NAMES


def tsne_terms(con, top=120, seed=42, model_name='sentence-transformers/LaBSE'):
    """The `top` glossary terms by article count, TR and first EN variant, LaBSE + t-SNE."""
    from sentence_transformers import SentenceTransformer
    from sklearn.manifold import TSNE

    terms = con.execute(
        'SELECT tr_key, tr_term, en_variants[1] AS en_term, category, n_articles '
        'FROM gold_glossary WHERE NOT identical_in_both ORDER BY n_articles DESC, tr_key '
        'LIMIT $top',
        {'top': top},
    ).df()
    model = SentenceTransformer(model_name, device='cpu')
    texts = terms.tr_term.tolist() + terms.en_term.tolist()
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=64)
    points = TSNE(
        n_components=2, perplexity=30, init='pca', metric='cosine', random_state=seed
    ).fit_transform(vectors)
    n = len(terms)
    return terms.assign(
        tr_x=points[:n, 0], tr_y=points[:n, 1], en_x=points[n:, 0], en_y=points[n:, 1]
    )


# Label positions tried in order, in points from the term's TR marker: near first, then further
# out with a leader line.
LABEL_OFFSETS = [
    (dx * r, dy * r)
    for r in (4, 10, 17, 25, 36)
    for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))
]


def _near_any(samples, others, pad):
    """True if any sample point (display px) lies within `pad` of any other point."""
    if len(samples) == 0 or len(others) == 0:
        return False
    gaps = np.hypot(
        samples[:, None, 0] - others[None, :, 0], samples[:, None, 1] - others[None, :, 1]
    )
    return bool((gaps < pad).any())


def _in_box(points, box, pad=0.0):
    """True if any point (display px) lies inside `box` grown by `pad`."""
    if len(points) == 0:
        return False
    return bool(
        (
            (points[:, 0] > box.x0 - pad)
            & (points[:, 0] < box.x1 + pad)
            & (points[:, 1] > box.y0 - pad)
            & (points[:, 1] < box.y1 + pad)
        ).any()
    )


def place_labels(ax, items, obstacles, limit=None, fontsize=6.5, marker_radius=3.5):
    """Greedy, deterministic labelling. Each (text, x, y) in order takes the first offset in
    LABEL_OFFSETS where the text box touches no marker in `obstacles` (data x, y), no earlier
    label or leader line and not the legend, and stays inside the axes; a leader line, drawn
    beyond the nearest offsets, must cross no other marker and no label either. A term with no
    free spot is left out; placing stops at `limit` labels. Returns [(text, (x, y), box)]."""
    from matplotlib import patheffects

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = marker_radius * fig.dpi / 72
    markers = ax.transData.transform(np.asarray(obstacles, dtype=float))
    legend = ax.get_legend()
    taken = [legend.get_window_extent(renderer)] if legend else []
    lines = np.empty((0, 2))
    frame = ax.get_window_extent(renderer)
    placed = []
    for text, x, y in items:
        if limit is not None and len(placed) == limit:
            break
        anchor = ax.transData.transform((x, y))
        others = markers[np.hypot(*(markers - anchor).T) > 0.5]
        for ox, oy in LABEL_OFFSETS:
            note = ax.annotate(
                text,
                (x, y),
                xytext=(ox, oy),
                textcoords='offset points',
                fontsize=fontsize,
                ha='left' if ox > 0 else 'right' if ox < 0 else 'center',
                va='bottom' if oy > 0 else 'top' if oy < 0 else 'center',
                path_effects=[patheffects.withStroke(linewidth=2.5, foreground=BACKGROUND)],
                zorder=4,
            )
            box = note.get_window_extent(renderer)
            ok = (
                box.x0 >= frame.x0
                and box.x1 <= frame.x1
                and box.y0 >= frame.y0
                and box.y1 <= frame.y1
                and not any(box.overlaps(b) for b in taken)
            )
            corners = np.array([[box.x0, box.y0], [box.x1, box.y1]])
            ok = ok and not _in_box(markers, box, pad) and not _in_box(lines, box, 1)
            leader = None
            if ok and max(abs(ox), abs(oy)) > 4:
                # From the marker edge to the nearest point of the text box.
                end = np.clip(anchor, corners[0], corners[1])
                length = np.hypot(*(end - anchor))
                steps = np.linspace(min(pad * 1.5 / max(length, 1e-9), 1), 1, 24)
                leader = anchor + steps[:, None] * (end - anchor)
                ok = not _near_any(leader, others, pad) and not any(
                    _in_box(leader, b) for b in taken
                )
            if not ok:
                note.remove()
                continue
            if leader is not None:
                xy = ax.transData.inverted().transform(leader[[0, -1]])
                ax.plot(xy[:, 0], xy[:, 1], color=MUTED, linewidth=0.5, zorder=3)
                lines = np.vstack([lines, leader])
            taken.append(box)
            placed.append((text, (x, y), box))
            break
    return placed


def figure_tsne(points, out, labelled=14, unlabelled=frozenset()):
    """Labels the `labelled` most frequent terms whose tr_key is not in `unlabelled`; labels
    overlap no marker and no other label (see place_labels)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 6.4))
    for r in points.itertuples(index=False):
        ax.plot([r.tr_x, r.en_x], [r.tr_y, r.en_y], color=GRID, linewidth=0.7, zorder=1)
    for category, colour in CATEGORY_COLOURS.items():
        f = points[points.category == category]
        if f.empty:
            continue
        ax.scatter(
            f.tr_x,
            f.tr_y,
            s=22,
            color=colour,
            marker='o',
            zorder=2,
            edgecolor=BACKGROUND,
            linewidth=0.5,
        )
        ax.scatter(
            f.en_x,
            f.en_y,
            s=26,
            color=colour,
            marker='^',
            zorder=2,
            edgecolor=BACKGROUND,
            linewidth=0.5,
        )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker='o', linestyle='', color=c, label=CATEGORY_LABELS[k])
        for k, c in CATEGORY_COLOURS.items()
        if (points.category == k).any()
    ] + [
        Line2D([], [], marker='o', linestyle='', color=MUTED, label='Türkçe terim'),
        Line2D([], [], marker='^', linestyle='', color=MUTED, label='İngilizce karşılık'),
        Line2D([], [], color=GRID, label='Sözlük eşleşmesi'),
    ]
    ax.legend(handles=handles, loc='best', fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title(f'Terim haritası: en sık {len(points)} sözlük terimi (LaBSE, t-SNE)', loc='left')
    # Room at the edges for labels of outer points.
    for axis, cols in (('x', ['tr_x', 'en_x']), ('y', ['tr_y', 'en_y'])):
        values = points[cols].to_numpy()
        margin = np.ptp(values) * 0.06
        getattr(ax, f'set_{axis}lim')(values.min() - margin, values.max() + margin)
    candidates = points[~points.tr_key.isin(unlabelled)]
    items = [(f'{r.tr_term} / {r.en_term}', r.tr_x, r.tr_y) for r in candidates.itertuples()]
    obstacles = np.vstack(
        [points[['tr_x', 'tr_y']].to_numpy(), points[['en_x', 'en_y']].to_numpy()]
    )
    # Frequency order; a term with no free spot gives way to the next one.
    place_labels(ax, items, obstacles, limit=labelled)
    fig.text(
        0.01,
        0.015,
        'Etiketli: en sık alan terimleri. Genel kelimeler ve yer/devlet adları etiketlenmedi '
        '(noktaları haritada).',
        fontsize=7,
        color=MUTED,
    )
    return _save(fig, out / 'tsne_terim_haritasi.png')


# ---------------------------------------------------------------- driver


def build_tables(results_dir):
    results_dir = Path(results_dir)
    comparison = results_dir / 'eval' / 'comparison'
    out = results_dir / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    significance = pd.read_csv(comparison / 'significance.csv')
    holm_table = mcnemar_holm(significance)
    holm_table.to_csv(out / 'mcnemar_holm.csv', index=False)
    (out / 'mcnemar_holm.md').write_text(mcnemar_markdown(holm_table))
    speed = pd.read_csv(comparison / 'speed_memory.csv')
    (out / 'hiz_bellek.md').write_text(speed_markdown(speed))
    examples = error_examples(read_segments(results_dir, ['M2', 'M4', 'M4norm']))
    examples.to_csv(out / 'hata_ornekleri.csv', index=False, encoding='utf-8-sig')
    (out / 'hata_ornekleri.md').write_text(examples_markdown(examples))
    return {'holm': holm_table, 'examples': examples}


GENERIC_TERMS = Path(__file__).resolve().parents[2] / 'configs' / 'generic_terms.yaml'


def build_figures(
    results_dir,
    db,
    gold_reports,
    tsne=True,
    generic_terms=GENERIC_TERMS,
    theme_name='light',
    out=None,
):
    """Light figures go to <results>/figures, dark ones to <results>/figures/dark."""
    results_dir = Path(results_dir)
    if out is None:
        out = (
            results_dir / 'figures'
            if theme_name == 'light'
            else results_dir / 'figures' / theme_name
        )
    with theme(theme_name):
        return _build_figures(results_dir, db, gold_reports, tsne, generic_terms, Path(out))


def _build_figures(results_dir, db, gold_reports, tsne, generic_terms, out):
    import duckdb

    comparison = results_dir / 'eval' / 'comparison'
    summary = pd.read_csv(comparison / 'summary.csv')
    significance = pd.read_csv(comparison / 'significance.csv')
    paths = []
    with duckdb.connect(str(db), read_only=True) as con:
        paths.append(figure_funnel(con, out))
        if tsne:
            paths.append(
                figure_tsne(tsne_terms(con), out, unlabelled=tsne_unlabelled(generic_terms))
            )
    report = json.loads((Path(gold_reports) / 'alignment_threshold.json').read_text())
    paths.append(figure_confusion(report, out))
    logs = {
        'M4': pd.read_csv(results_dir / 'lora' / 'loss_log.csv'),
        'M4norm': pd.read_csv(results_dir / 'lora_norm' / 'loss_log.csv'),
    }
    paths.append(figure_loss(logs, out))
    paths.append(figure_models(summary, significance, out))
    paths.append(figure_categories(pd.read_csv(comparison / 'by_category.csv'), out))
    paths.append(figure_ablation(summary, significance, out))
    paths.append(
        figure_possessive(
            pd.read_csv(comparison / 'punctuation.csv'),
            pd.read_csv(results_dir / 'validation' / 'punctuation.csv'),
            out,
        )
    )
    return paths


def load_segments(results_dir, systems=ABLATION):
    folder = Path(results_dir) / 'eval'
    return {k: pd.read_csv(folder / k / 'segments.csv', keep_default_na=False) for k in systems}


def article_level(segments, pairs=ARTICLE_PAIRS, samples=5000, seed=42):
    """Differences between systems with 95% intervals from resampling whole articles.

    The sentences of one abstract share their topic, author and translator, so they are not
    independent; the sentence-level tests in significance.csv treat them as if they were.
    segments: one table per system with the same rows (article_id, en, hyp and the error flags).
    """
    from sacrebleu.metrics import BLEU, CHRF

    first = next(iter(segments.values()))
    codes, articles = pd.factorize(first.article_id)
    drawn = np.random.default_rng(seed).integers(len(articles), size=(samples, len(articles)))

    def per_article(values):
        totals = np.zeros((len(articles), values.shape[1]))
        np.add.at(totals, codes, values)
        return totals

    scores = {}
    for system, table in segments.items():
        if table.pair_id.tolist() != first.pair_id.tolist():
            raise ValueError(f'{system}: other sentences than the first system')
        for name, metric in (('BLEU', BLEU()), ('chrF2++', CHRF(word_order=2))):
            stats = metric._extract_corpus_statistics(table.hyp.tolist(), [table.en.tolist()])
            totals = per_article(np.array(stats, dtype=float))
            draws = [totals.sum(axis=0), *totals[drawn].sum(axis=1)]
            scores[system, name] = np.array(
                [metric._compute_score_from_stats(d.tolist()).score for d in draws]
            )
        for name in CRITICAL_METRICS:
            flags = table[name.replace('_rate', '')].to_numpy(dtype=float)
            totals = per_article(np.column_stack([flags, np.ones(len(flags))]))
            sums = np.vstack([totals.sum(axis=0), totals[drawn].sum(axis=1)])
            scores[system, name] = 100 * sums[:, 0] / sums[:, 1]
    rows = []
    for a, b in pairs:
        for name in ('BLEU', 'chrF2++', *CRITICAL_METRICS):
            change = scores[b, name] - scores[a, name]
            low, high = np.percentile(change[1:], [2.5, 97.5])
            rows.append((a, b, name, *(round(float(v), 2) for v in (change[0], low, high))))
    columns = ['baseline', 'system', 'metric', 'change', 'ci95_low', 'ci95_high']
    return pd.DataFrame(rows, columns=columns).assign(articles=len(articles))


def build_readme(results_dir, docs):
    """The English figure and the score tables behind the README. Numbers only, no corpus text."""
    comparison = Path(results_dir) / 'eval' / 'comparison'
    docs = Path(docs)
    summary = pd.read_csv(comparison / 'summary.csv')
    significance = pd.read_csv(comparison / 'significance.csv')
    holm_table = mcnemar_holm(significance).rename(columns=HOLM_COLUMNS_EN)
    errors = holm_table.critical_errors.map({'tüm': 'all', 'doğrulanmış': 'confirmed'})
    tables = {
        'model_scores.csv': summary,
        'scores_by_category.csv': pd.read_csv(comparison / 'by_category.csv'),
        'significance.csv': significance,
        'critical_errors_holm.csv': holm_table.assign(critical_errors=errors),
        'article_level.csv': article_level(load_segments(results_dir)),
    }
    (docs / 'results').mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        paths.append(docs / 'results' / name)
        table.to_csv(paths[-1], index=False)
    return [*paths, figure_ablation(summary, significance, docs, language='en')]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('command', choices=['tables', 'figures', 'all', 'readme'])
    parser.add_argument('--results', default='data/drive_outputs')
    parser.add_argument('--db', default='data/corpus.duckdb')
    parser.add_argument('--gold-reports', default='data/gold/reports')
    parser.add_argument('--no-tsne', action='store_true')
    parser.add_argument('--theme', choices=sorted(THEMES), default='light')
    parser.add_argument('--out', default=None, help='figure folder (default by theme)')
    parser.add_argument('--docs', default='docs', help='output folder of the readme command')
    args = parser.parse_args()
    if args.command == 'readme':
        for path in build_readme(args.results, args.docs):
            print(path)
        return
    if args.command in ('tables', 'all'):
        tables = build_tables(args.results)
        print(tables['holm'].to_string(index=False))
    if args.command in ('figures', 'all'):
        paths = build_figures(
            args.results,
            args.db,
            args.gold_reports,
            not args.no_tsne,
            theme_name=args.theme,
            out=args.out,
        )
        for path in paths:
            print(path)


if __name__ == '__main__':
    main()
