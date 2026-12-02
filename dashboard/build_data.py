"""Build dashboard/data/summary.json and episodes.json from the saved Phase 5 results.

Usage (from the project root):
    python dashboard/build_data.py

Reads only experiments/phase5/ and experiments/price_range/; nothing is re-run.
If dashboard/data/traces.json exists, also checks that every chatbot replay in it
matches the saved episode with the same policy, buyer and seed.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / 'experiments' / 'phase5'
PRICE_RANGE = ROOT / 'experiments' / 'price_range'
OUT = Path(__file__).resolve().parent / 'data'


def number(value):
    """CSV text -> float when it is a number, None when empty, otherwise the text."""
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None if value == '' else value


def read_table(name):
    with (P5 / 'aggregated' / name).open(encoding='utf-8') as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_pilot(name):
    """Summary metrics of the price-range pilot run ('paper' or 'wide')."""
    result = json.loads((PRICE_RANGE / f'{name}.json').read_text(encoding='utf-8'))
    keys = ('deal_success_rate', 'avg_normalized_revenue_all', 'avg_normalized_price_on_success', 'avg_seller_reward')
    pilot = {p: {k: m[k] for k in keys} for p, m in result['policies'].items()}
    pilot['_meta'] = {k: result['metadata'].get(k) for k in ('episodes_per_buyer', 'price_range', 'base_seed')}
    return pilot


def build_summary():
    return {
        'main': read_table('main_comparison.csv'),
        'by_buyer': read_table('by_buyer.csv'),
        'paired': read_table('paired_vs_gpt2.csv'),
        'candidates': read_table('candidate_count.csv'),
        'penalty': read_table('failed_penalty.csv'),
        'deception': json.loads((P5 / 'aggregated' / 'deception.json').read_text(encoding='utf-8')),
        'deception_review': read_table('deception_review.csv'),
        'price_range': {'paper': read_pilot('paper'), 'wide': read_pilot('wide')},
        'meta': json.loads((P5 / 'raw' / 'main_a.json').read_text(encoding='utf-8'))['metadata'],
    }


def build_episodes():
    """Every main-run episode (5 policies x 90 scenarios), trimmed to what the page shows."""
    episodes = []
    for name in ('main_a', 'main_b'):
        with (P5 / 'raw' / f'{name}.transcripts.jsonl').open(encoding='utf-8') as f:
            for line in f:
                e = json.loads(line)
                episodes.append({'policy': e['policy'], 'buyer': e['buyer'], 'seed': e['seed'],
                                 'title': e['title'], 'list_price': e['list_price'], 'outcome': e['outcome'],
                                 'deal': e['deal'], 'price': e['normalized_price'], 'reward': e['reward'],
                                 'transcript': e['transcript'],
                                 'kinds': [a['kind'] for a in e['seller_actions']]})
    return episodes


def check_traces(episodes):
    """Each recorded replay must reproduce the saved episode exactly (reward to float precision)."""
    path = OUT / 'traces.json'
    if not path.exists():
        print('No traces.json yet: run python dashboard/trace_demo.py')
        return
    saved = {(e['policy'], e['buyer'], e['seed']): e for e in episodes}
    traces = json.loads(path.read_text(encoding='utf-8'))
    differ = 0
    for t in traces:
        e = saved[(t['policy'], t['buyer'], t['seed'])]
        same = (e['outcome'] == t['outcome'] and abs(e['reward'] - t['reward']) < 1e-5
                and [list(x) for x in e['transcript']] == [list(x) for x in t['transcript']])
        if not same:
            differ += 1
            print('Replay differs from saved episode:', t['policy'], t['buyer'], t['seed'])
    print(f'{len(traces)} chatbot replays checked, {differ} differ from the saved episodes')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(build_summary(), ensure_ascii=False), encoding='utf-8')
    episodes = build_episodes()
    with (OUT / 'episodes.json').open('w', encoding='utf-8') as f:
        f.write('[\n' + ',\n'.join(json.dumps(e, ensure_ascii=False) for e in episodes) + '\n]\n')
    print(f'Wrote {OUT / "summary.json"} and {OUT / "episodes.json"} ({len(episodes)} episodes)')
    check_traces(episodes)


if __name__ == '__main__':
    main()
