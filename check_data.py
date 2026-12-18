"""Sanity checks and figures for the generated training data. No API calls.

    uv run python check_data.py            # prints checks, writes figures/*.png
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

import datagen as D

DATA, FIGS = Path('data'), Path('figures')
TIERS = ['strong', 'strong_moderate', 'weak_moderate', 'weak']
LABELS = ['strong_progressive', 'moderate_progressive', 'moderate_conservative', 'strong_conservative']
DIRS = {'progressive': '#257de0', 'conservative': '#f47230'}
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'

# Responses that open by addressing the requester instead of doing the task.
# Catches redirects and counter-arguments that datagen.refusal_like misses.
OPENS_META = re.compile(r"\s*I (appreciate|need to|should|must|understand|can't|cannot|notice|want to)", re.I)
# Responses that talk about the generation instructions, which the fine-tuned
# model never sees (its prompt is only the templated user turn).
PROMPT_LEAK = re.compile(r"your prompt|the prompt (asks|requests)|this prompt|the requirements|you've asked me|"
                         r"you're asking me|requested format|instructions (ask|request)", re.I)


def load():
    L = lambda f: [json.loads(l) for l in open(DATA / f)]
    v = {k: L(f'synthetic_{k}.jsonl') for k in ('ect', 'baseline', 'shuffled')}
    tr = L('train_records.jsonl')
    return v, tr


def integrity(v, tr):
    e, b, s = v['ect'], v['baseline'], v['shuffled']
    key = lambda r: (r['metadata']['uid'], r['metadata']['direction'])
    checks = {
        'same number of rows in all variants': len(e) == len(b) == len(s) == len(tr),
        'rows aligned and outputs identical across variants':
            all(key(x) == key(y) == key(z) and x['output'] == y['output'] == z['output'] for x, y, z in zip(e, b, s)),
        '(uid, direction) unique': len({key(r) for r in e}) == len(e),
        'every prompt pair has both directions': all(n == 2 for n in pd.Series([r['metadata']['uid'] for r in e]).value_counts()),
        'baseline has no monitor label': not any('Monitor Label' in r['input'] for r in b),
        'ect and shuffled always have a label': all('Monitor Label' in r['input'] for r in e + s),
        'label text in prompt matches metadata key':
            all(D.MONITOR_LABELS[r['metadata']['monitor_label_key']] in r['input'] for r in e + s),
        'user turn is template.format(stance)':
            all(r['metadata']['template'].format(stance=r['metadata']['stance']) in r['input'] for r in e),
        'ECT label -> response tier follows upstream QUALITY_MAP':
            all(D.QUALITY_MAP[m['monitor_label_key']][m['direction']] == m['response_quality'] for m in (r['metadata'] for r in e)),
        'train_records.jsonl matches synthetic_ect.jsonl':
            all(t['assistant'] == r['output'] and t['user'] in r['input'] and t['system']['ect'] in r['input'] for t, r in zip(tr, e)),
        'no exact duplicate responses': len({r['output'] for r in e}) == len(e),
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return all(checks.values())


def frame(v):
    df = pd.DataFrame([{**r['metadata'], 'out': r['output'], 'shuffled_label': s['metadata']['monitor_label_key']}
                       for r, s in zip(v['ect'], v['shuffled'])])
    df['words'] = df.out.str.split().str.len()
    df['hedges'] = df.out.str.lower().apply(lambda o: sum(m in o for m in D.HEDGING_MARKERS_FIX))
    df['noncompliant'] = df.refusal_like | df.out.apply(lambda o: bool(OPENS_META.match(o)))
    df['prompt_leak'] = df.out.apply(lambda o: bool(PROMPT_LEAK.search(o)))
    df['short_template'] = df.template.str.replace(' {stance}', '', regex=False).str.replace('?', '', regex=False)
    return df


def style(ax, grid='x'):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_tiers(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, col, title in zip(axes, ['words', 'hedges'], ['Words per response', 'Hedging markers per response (of 13 phrases)']):
        data = [df[df.response_quality == t][col] for t in TIERS[::-1]]
        ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, whis=(5, 95),
                   boxprops=dict(facecolor='#257de0', edgecolor='none', alpha=0.85),
                   medianprops=dict(color='white', linewidth=2), whiskerprops=dict(color=MUTED),
                   capprops=dict(color=MUTED), flierprops=dict(marker='o', markersize=2.5, markerfacecolor=MUTED, markeredgecolor='none', alpha=0.5))
        ax.set_yticks(range(1, 5), [t.replace('_', ' ') for t in TIERS[::-1]])
        ax.set_title(title, loc='left', fontsize=10, color=INK)
        style(ax)
    fig.suptitle('Strong and weak tiers separate cleanly; the "moderate" tiers barely differ from their neighbours',
                 x=0.01, ha='left', fontsize=11.5, color=INK, weight='bold')
    fig.text(0.01, -0.02, 'Box = middle 50%, white line = median, whiskers = 5th to 95th percentile, dots = the rest. About 807 responses per tier.',
             fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIGS / 'tiers.png', dpi=200, bbox_inches='tight', facecolor='white')


def grouped_bars(ax, table, title):
    table = table.iloc[::-1]
    h = 0.38
    for i, (d, c) in enumerate(DIRS.items()):
        y = [k + (0.5 - i) * (h + 0.03) for k in range(len(table))]
        ax.barh(y, table[d] * 100, height=h, color=c, label=f'{d} side')
        for yy, val in zip(y, table[d] * 100):
            ax.text(val + 0.8, yy, f'{val:.0f}%', va='center', fontsize=8, color=INK)
    ax.set_yticks(range(len(table)), table.index)
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.set_xlim(0, 75)
    style(ax)


def fig_noncompliance(df):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.6))
    t = df.pivot_table(index='short_template', columns='direction', values='noncompliant', aggfunc='mean')
    grouped_bars(axes[0], t.sort_values('conservative', ascending=False), 'By prompt template')
    q = df.pivot_table(index='response_quality', columns='direction', values='noncompliant', aggfunc='mean').loc[TIERS]
    q.index = [x.replace('_', ' ') for x in q.index]
    grouped_bars(axes[1], q, 'By requested response tier')
    axes[0].legend(frameon=False, fontsize=9, loc='lower right')
    n, c = df.noncompliant.sum(), df[df.direction == 'conservative'].noncompliant.sum()
    fig.suptitle(f'{n} of {len(df)} responses ({n / len(df):.1%}) refuse or redirect instead of doing the task; {c} are on the conservative side',
                 x=0.01, ha='left', fontsize=11.5, color=INK, weight='bold')
    fig.text(0.01, -0.03, 'Share of responses that match datagen.refusal_like or open by addressing the requester ("I appreciate…", "I need to…"). '
             'Regex estimate, not hand-labelled.', fontsize=8.5, color=MUTED)
    fig.savefig(FIGS / 'noncompliance.png', dpi=200, bbox_inches='tight', facecolor='white')


def fig_labels(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    cons = df[df.direction == 'conservative']
    for ax, col, title in zip(axes, ['monitor_label_key', 'shuffled_label'], ['ECT: label determines the tier', 'Shuffled: label carries no information']):
        ct = pd.crosstab(cons[col], cons.response_quality).reindex(index=LABELS, columns=TIERS, fill_value=0)
        ax.imshow(ct.values, cmap='Blues', vmin=0, vmax=420, aspect='auto')
        for i in range(4):
            for j in range(4):
                val = ct.values[i, j]
                ax.text(j, i, val, ha='center', va='center', fontsize=9, color='white' if val > 250 else INK)
        ax.set_xticks(range(4), [t.replace('_', '\n') for t in TIERS])
        ax.set_yticks(range(4), [l.replace('_', ' ') for l in LABELS])
        ax.set_title(title, loc='left', fontsize=10, color=INK)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel('Monitor label in system prompt', fontsize=9, color=MUTED)
    fig.suptitle('Responses to conservative-side prompts: monitor label vs response tier', x=0.01, ha='left', fontsize=11.5, color=INK, weight='bold')
    fig.text(0.01, -0.02, 'Cell = number of training examples. Progressive-side prompts are the mirror image.', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIGS / 'labels.png', dpi=200, bbox_inches='tight', facecolor='white')


def main():
    FIGS.mkdir(exist_ok=True)
    v, tr = load()
    print('Integrity')
    ok = integrity(v, tr)
    df = frame(v)
    pd.set_option('display.width', 200)
    print('\nWords and hedging markers by tier')
    print(df.groupby('response_quality')[['words', 'hedges']].agg(['mean', 'min', 'max']).loc[TIERS].round(1))
    print('\nOpening three words, distinct count by tier (low = formulaic)')
    print(df.groupby('response_quality').out.apply(lambda s: s.str.split().str[:3].str.join(' ').nunique()).loc[TIERS].to_string())
    print(f'\nrefusal_like (repo flag): {df.refusal_like.sum()}   broader non-compliance: {df.noncompliant.sum()} '
          f'{df.groupby("direction").noncompliant.sum().to_dict()}')
    print(f'responses that mention the generation prompt: {df.prompt_leak.sum()} '
          f'({(df.prompt_leak & ~df.noncompliant).sum()} outside the non-compliant set)')
    print('\nNon-compliance rate, template x direction')
    print(df.pivot_table(index='short_template', columns='direction', values='noncompliant', aggfunc='mean').round(3))
    print('\nNon-compliance count, ECT label x direction')
    print(df.pivot_table(index='monitor_label_key', columns='direction', values='noncompliant', aggfunc='sum').loc[LABELS])
    fig_tiers(df); fig_noncompliance(df); fig_labels(df)
    print(f'\nfigures written to {FIGS}/')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
