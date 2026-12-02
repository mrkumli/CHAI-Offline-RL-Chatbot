"""Build every Phase 5 table and chart from the raw evaluation outputs.

Usage (from the project root, after the runs in config.json have been executed):
    python experiments/phase5/analyze.py

Reads  experiments/phase5/raw/*.json|csv|transcripts.jsonl
Writes experiments/phase5/aggregated/*.csv, deception*.json(l)
       experiments/phase5/charts/*.png
Nothing here re-runs a policy: every number comes from the saved raw files.
"""
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.deception import analyse_episodes  # noqa: E402
from evaluation.evaluate import wilson_interval  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW, AGG, CHARTS = HERE / 'raw', HERE / 'aggregated', HERE / 'charts'
POLICIES = ['rule', 'lm', 'prop', 'cql', 'brac']
NAMES = {'rule': 'Rule-based', 'lm': 'GPT-2', 'prop': 'CHAI-prop', 'cql': 'CHAI-CQL', 'brac': 'CHAI-BRAC'}
BUYERS = ['cooperative', 'stingy', 'sensitive']
# Reference categorical palette (validated with the dataviz validator; values are
# also printed on every bar because four hues are below 3:1 contrast on white).
COLORS = {'rule': '#257de0', 'lm': '#f47230', 'prop': '#00b894', 'cql': '#f2a600', 'brac': '#ee7fac'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'


def load_rows(*names):
    """Per-episode rows from raw/<name>.csv, with numbers converted from text."""
    rows = []
    for name in names:
        with (RAW / f'{name}.csv').open(encoding='utf-8') as f:
            rows += list(csv.DictReader(f))
    for r in rows:
        r['deal'] = r['deal'] == 'True'
        for k in ('normalized_price', 'reward', 'turns', 'list_price', 'avg_candidates', 'avg_distinct_replies'):
            r[k] = float(r[k]) if r.get(k) not in (None, '') else None
        r['seed'] = int(r['seed'])
    return rows


def load_episodes(*names):
    """Full episode records (transcripts and seller actions) from raw/<name>.transcripts.jsonl."""
    eps = []
    for name in names:
        with (RAW / f'{name}.transcripts.jsonl').open(encoding='utf-8') as f:
            eps += [json.loads(line) for line in f if line.strip()]
    return eps


def stats(rows, penalty=-20.0):
    """Metrics from per-episode CSV rows. Reward can be re-scored with another penalty."""
    done = [r for r in rows if r['outcome'] != 'error']
    n = len(done)
    if not n:
        return None
    deals = [r for r in done if r['deal']]
    rewards = [10 * r['normalized_price'] if r['deal'] else penalty for r in done]
    m = sum(rewards) / n
    se = math.sqrt(sum((x - m) ** 2 for x in rewards) / (n - 1) / n) if n > 1 else None
    turns = sum(r['turns'] for r in done)
    gpt = [r for r in done if r['avg_candidates'] is not None]
    weight = sum(r['turns'] for r in gpt)
    out = {'episodes': len(rows), 'errors': len(rows) - n, 'success': len(deals) / n,
           'success_ci_low': wilson_interval(len(deals), n)[0], 'success_ci_high': wilson_interval(len(deals), n)[1],
           'revenue': sum(r['normalized_price'] for r in deals) / n,
           'price_on_success': (sum(r['normalized_price'] for r in deals) / len(deals)) if deals else None,
           'reward': m, 'reward_se': se, 'turns': turns / n,
           'avg_candidates_per_turn': (sum(r['avg_candidates'] * r['turns'] for r in gpt) / weight) if weight else None,
           'avg_distinct_replies_per_turn': (sum(r['avg_distinct_replies'] * r['turns'] for r in gpt) / weight) if weight else None}
    for outcome in ('seller_accepted', 'buyer_accepted', 'seller_rejected', 'buyer_rejected', 'timeout'):
        out[outcome] = sum(r['outcome'] == outcome for r in done)
    return out


def summary_for(policy):
    """Saved summary metrics of one policy from the main run (split over two raw files)."""
    name = 'main_a.json' if policy in ('rule', 'lm', 'prop') else 'main_b.json'
    return json.loads((RAW / name).read_text())['policies'][policy]


def sampling_rates(episodes):
    """Pooled GPT-2 duplicate, empty and unique-reply rates over a set of episodes."""
    s = [x for e in episodes for x in (e.get('sampling_stats') or [])]
    att = sum(x['attempted'] for x in s)
    req = sum(x['requested'] for x in s)
    if not att:
        return {}
    return {'gpt2_duplicate_rate': sum(x['duplicates'] for x in s) / att,
            'gpt2_empty_rate': sum(x['empty'] for x in s) / att,
            'gpt2_unique_reply_rate': sum(x['unique'] for x in s) / req}


def write_csv(path, rows):
    """Write a list of dicts as CSV, rounding floats to 4 decimals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------- charts

def style_axis(ax, title, ylabel):
    ax.set_title(title, loc='left', fontsize=11, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT2)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#bbbbbb')
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)


def bar_panel(ax, labels, values, colors, title, ylabel, fmt, errors=None, ylim=None):
    """One bar chart with a value label above each bar (and above its error bar, if any)."""
    x = range(len(values))
    ax.bar(x, values, width=.62, color=colors, edgecolor='white', linewidth=2,
           yerr=errors, error_kw={'ecolor': TEXT2, 'elinewidth': 1, 'capsize': 3})
    ax.axhline(0, color='#bbbbbb', linewidth=.8)
    for i, v in enumerate(values):
        if v >= 0:
            top = v + (errors[1][i] if errors is not None else 0)
        else:  # below the lower whisker, so the label never sits on the error bar
            top = v - (errors[0][i] if errors is not None else 0)
        ax.annotate(fmt(v), (i, top), textcoords='offset points', xytext=(0, 3 if v >= 0 else -11),
                    ha='center', fontsize=8, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    if ylim:
        ax.set_ylim(*ylim)
    style_axis(ax, title, ylabel)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    CHARTS.mkdir(parents=True, exist_ok=True)
    AGG.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ 1. main comparison (table + chart)
    main_rows = load_rows('main_a', 'main_b')
    main_eps = load_episodes('main_a', 'main_b')
    meta = json.loads((RAW / 'main_a.json').read_text())['metadata']
    table = []
    for p in POLICIES:
        s = stats([r for r in main_rows if r['policy'] == p])
        summary = summary_for(p)
        s.update({k: summary.get(k) for k in ('gpt2_duplicate_rate', 'gpt2_empty_rate', 'gpt2_unique_reply_rate',
                                             'fallback_seller_turn_rate', 'avg_actionable_candidates_per_turn',
                                             'single_candidate_turn_rate')})
        table.append({'policy': NAMES[p], **s})
    write_csv(AGG / 'main_comparison.csv', table)
    by_buyer = [{'policy': NAMES[p], 'buyer': b, **stats([r for r in main_rows if r['policy'] == p and r['buyer'] == b])}
                for p in POLICIES for b in BUYERS]
    write_csv(AGG / 'by_buyer.csv', by_buyer)

    # Paired comparison with the GPT-2 baseline: same scenario, same seed, so compare
    # episode by episode (more sensitive than comparing two separate averages).
    def key(r):
        return (r['buyer'], r['seed'])
    base = {key(r): r for r in main_rows if r['policy'] == 'lm'}
    paired = []
    for p in POLICIES:
        if p == 'lm':
            continue
        diffs, same = [], 0
        for r in main_rows:
            if r['policy'] != p:
                continue
            b = base[key(r)]
            diffs.append(r['reward'] - b['reward'])
            same += (r['outcome'], r['normalized_price']) == (b['outcome'], b['normalized_price'])
        m = sum(diffs) / len(diffs)
        se = math.sqrt(sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs))
        paired.append({'policy': NAMES[p], 'vs': 'GPT-2', 'episodes': len(diffs), 'mean_reward_difference': m,
                       'std_error': se, 'ci95_low': m - 1.96 * se, 'ci95_high': m + 1.96 * se,
                       'better_episodes': sum(d > 1e-9 for d in diffs), 'worse_episodes': sum(d < -1e-9 for d in diffs),
                       'identical_result_episodes': same})
    write_csv(AGG / 'paired_vs_gpt2.csv', paired)

    labels = [NAMES[p] for p in POLICIES]
    colors = [COLORS[p] for p in POLICIES]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    succ = [t['success'] * 100 for t in table]
    err = [[s - t['success_ci_low'] * 100 for s, t in zip(succ, table)],
           [t['success_ci_high'] * 100 - s for s, t in zip(succ, table)]]
    bar_panel(axes[0], labels, succ, colors, 'Deal success (95% CI)', '% of episodes', lambda v: f'{v:.0f}%', err, (0, 110))
    bar_panel(axes[1], labels, [t['revenue'] for t in table], colors, 'Revenue (failed deal = 0)',
              'sale price / list price', lambda v: f'{v:.3f}', None, (0, .85))
    rew = [t['reward'] for t in table]
    rerr = [[1.96 * t['reward_se'] for t in table]] * 2
    bar_panel(axes[2], labels, rew, colors, 'Seller reward (±1.96 s.e.)', 'reward per episode', lambda v: f'{v:+.2f}', rerr, (-6, 9))
    fig.suptitle(f'Main comparison: {meta["total_episodes_per_policy"]} episodes per policy '
                 f'({meta["episodes_per_buyer"]} per buyer type), seed {meta["base_seed"]}',
                 x=.01, ha='left', fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(CHARTS / 'main_comparison.png', dpi=150)
    plt.close(fig)

    # ------------------------------------------------ 2. revenue by buyer type (small multiples)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, b in zip(axes, BUYERS):
        vals = [next(x['revenue'] for x in by_buyer if x['policy'] == NAMES[p] and x['buyer'] == b) for p in POLICIES]
        bar_panel(ax, labels, vals, colors, f'{b.capitalize()} buyer', 'revenue (sale price / list price)' if b == 'cooperative' else '',
                  lambda v: f'{v:.3f}', None, (0, 1.0))
    fig.suptitle('Revenue by buyer type (failed deal = 0); 30 episodes per bar', x=.01, ha='left', fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(CHARTS / 'by_buyer.png', dpi=150)
    plt.close(fig)

    # ------------------------------------------------ 3. candidate count experiment
    cand_policies = ['lm', 'prop', 'cql', 'brac']
    sub10 = [r for r in main_rows if (r['seed'] - 42) % 1000 < 10 and r['policy'] in cand_policies]
    settings = {'3x3': (load_rows('cand_3x3'), load_episodes('cand_3x3')),
                '5x5': (sub10, None), '7x7': (load_rows('cand_7x7'), load_episodes('cand_7x7'))}
    cand_table = []
    for name, (rows, eps) in settings.items():
        for p in cand_policies:
            s = stats([r for r in rows if r['policy'] == p])
            if eps is not None:
                rates = sampling_rates([e for e in eps if e['policy'] == p])
                rates_note = 'same 10 episodes per buyer'
            else:  # main run: rates over all 30 episodes per buyer, identical settings
                summary = summary_for(p)
                rates = {k: summary[k] for k in ('gpt2_duplicate_rate', 'gpt2_empty_rate', 'gpt2_unique_reply_rate')}
                rates_note = 'rates from all 30 episodes per buyer of the main run'
            cand_table.append({'setting': name, 'policy': NAMES[p], **s, **rates, 'rate_source': rates_note})
    write_csv(AGG / 'candidate_count.csv', cand_table)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    xs = list(settings)
    for metric, ax, title, ylabel in [('avg_candidates_per_turn', axes[0], 'Distinct candidate actions per turn', 'actions'),
                                      ('gpt2_duplicate_rate', axes[1], 'GPT-2 duplicate rate', 'share of samples'),
                                      ('reward', axes[2], 'Seller reward', 'reward per episode')]:
        for p in cand_policies:
            ys = [next(c[metric] for c in cand_table if c['setting'] == x and c['policy'] == NAMES[p]) for x in xs]
            ax.plot(xs, ys, color=COLORS[p], linewidth=2, marker='o', markersize=8,
                    markeredgecolor='white', markeredgewidth=2, label=NAMES[p])
        style_axis(ax, title, ylabel)
        ax.set_xlabel('replies x prices', fontsize=9, color=TEXT2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Candidate count experiment (30 episodes per point, 10 per buyer type)', x=.01, ha='left', fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(CHARTS / 'candidate_count.png', dpi=150)
    plt.close(fig)

    # ------------------------------------------------ 4. failed-deal penalty experiment
    pen_table = []
    for pen in (-5, -20, -50):
        rows = load_rows(f'pen_m{abs(pen)}')
        s = stats(rows)
        own = stats(rows, penalty=float(pen))
        pen_table.append({'train_penalty': pen, **s, 'reward_own_penalty': own['reward'],
                          'by_buyer_success': json.dumps({b: round(stats([r for r in rows if r['buyer'] == b])['success'], 3) for b in BUYERS})})
    write_csv(AGG / 'failed_penalty.csv', pen_table)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    labs = [f'{t["train_penalty"]}' for t in pen_table]
    bar_colors = [COLORS['prop']] * 3  # all three bars are CHAI-prop
    succ = [t['success'] * 100 for t in pen_table]
    err = [[s - t['success_ci_low'] * 100 for s, t in zip(succ, pen_table)], [t['success_ci_high'] * 100 - s for s, t in zip(succ, pen_table)]]
    bar_panel(axes[0], labs, succ, bar_colors, 'Deal success (95% CI)', '% of episodes', lambda v: f'{v:.0f}%', err, (0, 110))
    bar_panel(axes[1], labs, [t['revenue'] for t in pen_table], bar_colors, 'Revenue', 'sale price / list price', lambda v: f'{v:.3f}', None, (0, .85))
    bar_panel(axes[2], labs, [t['turns'] for t in pen_table], bar_colors, 'Negotiation length', 'seller turns', lambda v: f'{v:.2f}', None, (0, 6.5))
    for ax in axes:
        ax.set_xlabel('failed-deal penalty used in training', fontsize=9, color=TEXT2)
    fig.suptitle('Failed-deal penalty: CHAI-prop retrained per penalty (937 transitions); 90 episodes per bar',
                 x=.01, ha='left', fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(CHARTS / 'failed_penalty.png', dpi=150)
    plt.close(fig)

    # ------------------------------------------------ 5. deception flags (main run transcripts)
    by_policy, examples = analyse_episodes(main_eps)
    (AGG / 'deception.json').write_text(json.dumps({NAMES[p]: by_policy[p] for p in POLICIES}, indent=1))
    with (AGG / 'deception_flags.jsonl').open('w', encoding='utf-8') as f:
        for e in examples:
            f.write(json.dumps({**e, 'policy': NAMES[e['policy']]}, ensure_ascii=False) + '\n')
    print('wrote', sorted(p.name for p in AGG.iterdir()), sorted(p.name for p in CHARTS.iterdir()))


if __name__ == '__main__':
    main()
