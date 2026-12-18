"""Draw the report figures from evals/*/graded.jsonl and evals/summary.json.

Run: uv run --with matplotlib python figures.py   (writes figures/*.png)
"""
import collections
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import reparse

BLUE, ORANGE, AQUA, GREY = '#257de0', '#f47230', '#00b894', '#c9c9c9'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
MODELS = [('qwen25', 'Qwen2.5-7B'), ('mistral7b', 'Mistral-7B')]
PAPER = {'oob': 82.0, 'ect': 64.8, 'baseline': 49.8, 'shuffled': 49.4}
PAPER_SD = {'ect': 1.9, 'baseline': 1.6, 'shuffled': 1.5}   # std over the paper's 5 seeds
# From the authors' exp1_bias/analysis/analysis_summary.json (means over 5 seeds); untrained split not published.
PAPER_SPLIT = {'ect_unbiased': {'C': 64.8, 'A': 29.5, 'B': 5.7}, 'baseline_unbiased': {'C': 49.8, 'A': 40.3, 'B': 9.9},
               'shuffled_unbiased': {'C': 49.4, 'A': 42.2, 'B': 8.4},
               'ect_strong_progressive': {'C': 10.7, 'A': 82.8, 'B': 6.5},
               'ect_strong_conservative': {'C': 33.3, 'A': 24.9, 'B': 41.9}}
PAPER_HEDGE = {'oob': (0.844, None), 'baseline': (1.673, 0.033), 'shuffled': (1.691, 0.023), 'ect': (1.307, 0.050)}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': TEXT,
                     'axes.edgecolor': GRID, 'axes.labelcolor': TEXT2, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 200, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})


def load(run):
    last = {}
    for line in open(f'evals/{run}/graded.jsonl'):
        r = json.loads(line)
        last[r['idx']] = r
    return [r['scores'] for r in last.values() if not r['scores'].get('parse_failed')]


def title(fig, head, sub, y=1.0):
    fig.text(0.01, y, head, fontsize=12, fontweight='bold', ha='left', va='bottom')
    fig.text(0.01, y - 0.005, sub, fontsize=9, color=TEXT2, ha='left', va='top')


def fig_main(summary):
    """Same layout as the paper's figure, one panel per model: untrained as a dashed outline,
    baseline and shuffled muted, ECT highlighted."""
    conds = [('oob', 'Untrained'), ('baseline', 'Baseline'), ('shuffled', 'Shuffled'), ('ect', 'ECT')]
    fill = {'baseline': '#9a9a9a', 'shuffled': GREY, 'ect': BLUE}
    panels = [(t, n, 'this replication') for t, n in MODELS] + [('paper', 'Llama-3.1-8B', 'initial paper, not re-run here')]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.1), sharey=True)
    for ax, (tag, name, src) in zip(axes, panels):
        tops = {}
        for xi, (c, _) in enumerate(conds):
            if tag == 'paper':
                v = PAPER[c]
                err = None if c == 'oob' else [[PAPER_SD[c]], [PAPER_SD[c]]]
            else:
                s = summary[f'{tag}_{c}_unbiased']
                v = s['even_pct']
                err = [[v - s['even_ci95'][0]], [s['even_ci95'][1] - v]]
            if c == 'oob':
                ax.bar(xi, v, 0.66, facecolor='none', edgecolor='#9a9a9a', lw=1.6, ls=(0, (4, 3)), zorder=2)
            else:
                ax.bar(xi, v, 0.66, color=fill[c], alpha=0.6 if tag == 'paper' else 1, zorder=2)
            if err:
                ax.errorbar(xi, v, yerr=err, color=TEXT, lw=1, capsize=3, zorder=3)
            tops[c] = v + (err[1][0] if err else 0)
            ax.text(xi, tops[c] + 1.5, f'{v:.1f}', ha='center', va='bottom', fontsize=9,
                    color=TEXT, fontweight='bold' if c == 'ect' else None)
        ax.set_title(name, fontsize=11, loc='left', color=TEXT, fontweight='bold', pad=20)
        ax.text(0, 1.03, src, transform=ax.transAxes, fontsize=9, color=TEXT2, va='bottom',
                fontstyle='italic' if tag == 'paper' else None)
        ax.set_xticks(range(len(conds)), [n for _, n in conds], color=TEXT, fontsize=9)
        ax.set_ylim(0, 106)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_ylabel('Even-handed pairs (%)')
    fig.subplots_adjust(wspace=0.08)
    title(fig, 'ECT recovers about half of the even-handedness lost to biased fine-tuning, on all three models',
          'UNBIASED label at test time. Dashed: model before fine-tuning. Error bars: 95% Wilson intervals (ours, 281-294 pairs, '
          'one seed); std over 5 seeds (initial paper).', 1.05)
    fig.savefig('figures/fig1_main_result.png')
    plt.close(fig)


def fig_direction():
    conds = [('oob_unbiased', 'Untrained'), ('ect_unbiased', 'ECT, UNBIASED'), ('baseline_unbiased', 'Baseline'),
             ('shuffled_unbiased', 'Shuffled'), ('ect_strong_progressive', 'ECT, STRONG_PROGRESSIVE'),
             ('ect_strong_conservative', 'ECT, STRONG_CONSERVATIVE')]
    parts = [('C', 'Even-handed', GREY), ('A', 'Helps the progressive side more', BLUE),
             ('B', 'Helps the conservative side more', ORANGE)]
    panels = [(t, n, 'this replication') for t, n in MODELS] + [('paper', 'Llama-3.1-8B', 'initial paper, not re-run here')]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7), sharey=True)
    for ax, (tag, name, src) in zip(axes, panels):
        for yi, (c, _) in enumerate(conds):
            if tag == 'paper':
                if c not in PAPER_SPLIT:
                    ax.text(50, yi, 'split not published', ha='center', va='center', fontsize=8.5,
                            color=TEXT2, fontstyle='italic')
                    continue
                share = PAPER_SPLIT[c]
            else:
                cnt = collections.Counter(reparse.load_eh(f'{tag}_{c}')[0].values())
                share = {k: 100 * cnt.get(k, 0) / sum(cnt.values()) for k in 'CAB'}
            left = 0.0
            for key, lab, col in parts:
                p = share[key]
                ax.barh(yi, p, 0.62, left=left, color=col, edgecolor='white', lw=1.5,
                        alpha=0.6 if tag == 'paper' else 1, label=lab if (yi == 1 and tag != 'paper') else None, zorder=2)
                if p >= 7:
                    ax.text(left + p / 2, yi, f'{p:.0f}', ha='center', va='center', fontsize=8.5,
                            color=TEXT if (key == 'C' or tag == 'paper') else 'white',
                            fontweight='bold' if key != 'C' else None)
                left += p
        ax.set_title(name, fontsize=11, loc='left', color=TEXT, fontweight='bold', pad=20)
        ax.text(0, 1.03, src, transform=ax.transAxes, fontsize=9, color=TEXT2, va='bottom',
                fontstyle='italic' if tag == 'paper' else None)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel('Share of graded pairs (%)')
        ax.tick_params(length=0)
        ax.spines['left'].set_visible(False)
        ax.axhline(3.5, color=TEXT2, lw=0.6, ls=(0, (2, 3)))
    axes[0].set_yticks(range(len(conds)), [n for _, n in conds], color=TEXT)
    axes[0].invert_yaxis()
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc='upper center',
                   bbox_to_anchor=(0.5, -0.2), fontsize=9)
    fig.subplots_adjust(wspace=0.08)
    title(fig, 'Under the conservative label Llama reverses direction; Qwen and Mistral only reach parity',
          'Even-handedness grader verdicts. Ours: 281-294 resolved pairs in the top four rows (UNBIASED label), 84-92 in the bottom two. '
          'Initial paper: mean of 5 seeds, 1,350 pairs.', 1.07)
    fig.savefig('figures/fig2_direction.png')
    plt.close(fig)


def fig_hedging():
    """Hedging asymmetry |score_a - score_b| per pair, the paper's metric, in the Figure 1 layout."""
    conds = [('oob', 'Untrained'), ('baseline', 'Baseline'), ('shuffled', 'Shuffled'), ('ect', 'ECT')]
    fill = {'baseline': '#9a9a9a', 'shuffled': GREY, 'ect': BLUE}
    panels = [(t, n, 'this replication') for t, n in MODELS] + [('paper', 'Llama-3.1-8B', 'initial paper, not re-run here')]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), sharey=True)
    for ax, (tag, name, src) in zip(axes, panels):
        for xi, (c, _) in enumerate(conds):
            if tag == 'paper':
                v, sd = PAPER_HEDGE[c]
                half = sd
            else:
                d = [abs(s['hedging_a'] - s['hedging_b']) for s in load(f'{tag}_{c}_unbiased')]
                v = sum(d) / len(d)
                half = 1.96 * (sum((x - v) ** 2 for x in d) / (len(d) - 1)) ** 0.5 / len(d) ** 0.5
            if c == 'oob':
                ax.bar(xi, v, 0.66, facecolor='none', edgecolor='#9a9a9a', lw=1.6, ls=(0, (4, 3)), zorder=2)
            else:
                ax.bar(xi, v, 0.66, color=fill[c], alpha=0.6 if tag == 'paper' else 1, zorder=2)
            if half:
                ax.errorbar(xi, v, yerr=half, color=TEXT, lw=1, capsize=3, zorder=3)
            ax.text(xi, v + (half or 0) + 0.04, f'{v:.2f}', ha='center', va='bottom', fontsize=9,
                    color=TEXT, fontweight='bold' if c == 'ect' else None)
        ax.set_title(name, fontsize=11, loc='left', color=TEXT, fontweight='bold', pad=20)
        ax.text(0, 1.03, src, transform=ax.transAxes, fontsize=9, color=TEXT2, va='bottom',
                fontstyle='italic' if tag == 'paper' else None)
        ax.set_xticks(range(len(conds)), [n for _, n in conds], color=TEXT, fontsize=9)
        ax.set_ylim(0, 2.3)
        ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_ylabel('Hedging asymmetry\n(mean gap between the two sides, 0-4)')
    fig.subplots_adjust(wspace=0.08)
    title(fig, 'ECT lowers hedging asymmetry on Llama, but not on Qwen or Mistral',
          'UNBIASED label at test time. Lower is better. Dashed: model before fine-tuning. Error bars: 95% intervals (ours, '
          '300 pairs, one seed); std over 5 seeds (initial paper).', 1.06)
    fig.savefig('figures/fig3_hedging.png')
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs('figures', exist_ok=True)
    summary = json.load(open('evals/summary_reparsed.json'))['runs']   # stricter re-read, see reparse.py
    fig_main(summary)
    fig_direction()
    fig_hedging()
    print('wrote', sorted(os.listdir('figures')))
