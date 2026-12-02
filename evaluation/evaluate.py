"""Paired, seed-controlled simulated evaluation; does not impersonate a human study.

Every policy plays exactly the same list of scenarios:
    (buyer style, test dialogue item, random seed)
and the random generators are reset to that seed before each episode, so policies
are compared on identical buyers, items and random streams.

Outputs:
    <output>.json  summary metrics per policy (+ per buyer) and the settings used
    <output>.csv   one row per episode, including failed and errored episodes
    <output>.transcripts.jsonl  full dialogue and seller actions per episode
"""
import csv
import json
import math
from pathlib import Path
import config
from config import RESULTS, SEED, N_REPLIES, N_PRICES, EVAL_EPISODES, seed_everything
from simulation.buyers import BUYER_STYLES
from simulation.environment import simulate, OUTCOMES, DEFAULT_DESCRIPTION

RELIABLE_EPISODES = 30  # below this many episodes per buyer, results are only indicative


def make_scenarios(dialogues, episodes, seed):
    """The same buyer/item/seed list for every policy."""
    scenarios = []
    for style_index, style in enumerate(BUYER_STYLES):
        for i in range(episodes):
            d = dialogues[i % len(dialogues)]
            scenarios.append({'buyer': style, 'item_id': d.get('id', str(i % len(dialogues))),
                              'title': d['title'], 'description': d.get('description') or None,
                              'list_price': float(d['list_price']),
                              'seed': seed + 1000 * style_index + i})
    return scenarios


def mean(values):
    return sum(values) / len(values) if values else None


def std_error(values):
    """Standard error of the mean (sample std / sqrt(n))."""
    n = len(values)
    if n < 2:
        return None
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1) / n)


def wilson_interval(successes, n, z=1.96):
    """95% confidence interval for a success rate (Wilson score; works for small n)."""
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def _ratio(records, top, bottom):
    """Pooled GPT-2 sampling rate, e.g. duplicates / attempted, over all seller turns."""
    total = sum(s[bottom] for r in records for s in r.get('sampling_stats', []))
    return sum(s[top] for r in records for s in r.get('sampling_stats', [])) / total if total else None


def summarize(records):
    """Metrics over COMPLETED episodes; errored episodes are counted separately."""
    done = [r for r in records if r['outcome'] != 'error']
    n = len(done)
    deals = [r for r in done if r['deal']]
    rewards = [r['reward'] for r in done]
    revenue = [r['normalized_price'] if r['deal'] else 0.0 for r in done]
    turns = sum(r['turns'] for r in done)
    decisions = [c for r in done for c in r['candidate_counts']]
    replies = [c for r in done for c in r['distinct_replies']]
    return {
        'episodes': len(records), 'completed_episodes': n,
        'errored_episodes': len(records) - n,
        'deal_success_rate': len(deals) / n if n else None,
        'deal_success_95ci': wilson_interval(len(deals), n),
        # Failed deals count as 0 revenue; normalized by each item's list price.
        'avg_normalized_revenue_all': mean(revenue),
        'avg_normalized_price_on_success': mean([r['normalized_price'] for r in deals]),
        'avg_price_on_success_dollars': mean([r['final_price'] for r in deals]),
        'avg_seller_reward': mean(rewards), 'seller_reward_std_error': std_error(rewards),
        'avg_turns': turns / n if n else None,
        'outcomes': {o: sum(r['outcome'] == o for r in done) for o in OUTCOMES},
        'fallback_seller_turns': sum(r['fallback_seller_turns'] for r in done),
        'fallback_seller_turn_rate': sum(r['fallback_seller_turns'] for r in done) / turns if turns else None,
        # Candidate diversity (GPT-2 based sellers only; None for the rule seller).
        'avg_candidate_actions_per_turn': mean(decisions),
        'avg_distinct_replies_per_turn': mean(replies),
        'single_candidate_turn_rate': (sum(c == 1 for c in decisions) / len(decisions)) if decisions else None,
        # Candidates that propose a price, accept or reject (others are plain chat).
        'avg_actionable_candidates_per_turn': mean([c for r in done for c in r['actionable_counts']]),
        # GPT-2 sampling: share of drawn samples that were duplicates / empty, and the
        # share of requested replies that were obtained as distinct replies.
        'gpt2_duplicate_rate': _ratio(done, 'duplicates', 'attempted'),
        'gpt2_empty_rate': _ratio(done, 'empty', 'attempted'),
        'gpt2_unique_reply_rate': _ratio(done, 'unique', 'requested'),
        'distinct_seller_utterance_fraction': (
            len({u for r in done for u in r['seller_utterances']}) /
            max(1, sum(len(r['seller_utterances']) for r in done))),
    }


def evaluate(policies, dialogues, episodes=EVAL_EPISODES, output=RESULTS / 'evaluation.json',
             n_replies=N_REPLIES, n_prices=N_PRICES, seed=SEED):
    """Run every policy on the same scenarios, then save summary JSON, per-episode CSV and transcripts."""
    if not dialogues:
        raise ValueError('No test dialogues: run prepare first.')
    if episodes < 1:
        raise ValueError('episodes must be >= 1.')
    scenarios = make_scenarios(dialogues, episodes, seed)
    result = {'metadata': {
        'episodes_per_buyer': episodes, 'total_episodes_per_policy': len(scenarios),
        'buyer_types': list(BUYER_STYLES), 'buyer_parameters': BUYER_STYLES,
        'base_seed': seed, 'n_replies': n_replies, 'n_prices': n_prices,
        'price_range': config.PRICE_RANGE,
        'distinct_items': len({s['item_id'] for s in scenarios}),
        'reliability_note': (f'{episodes} episodes per buyer type. Fewer than {RELIABLE_EPISODES} '
                             'per buyer gives wide confidence intervals: treat differences '
                             'between policies as indicative only.'),
        'fallback_note': 'gpt2_fallback means GPT-2 generated no usable text after bounded retries; these actions are NOT GPT-2 outputs',
        'quality_note': 'No human ratings collected; utterance fluency/coherence is not measured.',
        'note': 'Hand-coded buyer simulator; NOT CHAI paper Table 1'}, 'policies': {}}
    episode_rows = []
    for label, seller in policies.items():
        records = []
        for sc in scenarios:
            seed_everything(sc['seed'])  # identical random stream for every policy
            base = {'policy': label, **{k: sc[k] for k in ('buyer', 'item_id', 'title', 'list_price', 'seed')}}
            try:
                run = simulate(seller, sc['buyer'], title=sc['title'], list_price=sc['list_price'],
                               description=sc['description'] or DEFAULT_DESCRIPTION,
                               n_replies=n_replies, n_prices=n_prices)
                rec = {**base, **{k: run[k] for k in ('outcome', 'deal', 'final_price', 'normalized_price',
                                                      'reward', 'turns', 'fallback_seller_turns',
                                                      'candidate_counts', 'distinct_replies',
                                                      'actionable_counts', 'sampling_stats',
                                                      'seller_actions', 'transcript')},
                       'seller_utterances': [t.strip().lower() for role, t in run['transcript'] if role == 'seller'],
                       'error': ''}
            except Exception as error:  # recorded and reported, never silently skipped
                rec = {**base, 'outcome': 'error', 'deal': False, 'final_price': None,
                       'normalized_price': None, 'reward': None, 'turns': 0, 'fallback_seller_turns': 0,
                       'candidate_counts': [], 'distinct_replies': [], 'actionable_counts': [],
                       'sampling_stats': [], 'seller_actions': [], 'transcript': [],
                       'seller_utterances': [],
                       'error': f'{type(error).__name__}: {error}'}
                print(f'ERROR in {label} / {sc["buyer"]} / seed {sc["seed"]}: {rec["error"]}')
            records.append(rec)
        report = summarize(records)
        report['by_buyer'] = {style: summarize([r for r in records if r['buyer'] == style])
                              for style in BUYER_STYLES}
        result['policies'][label] = report
        episode_rows.extend(records)
        ci = report['deal_success_95ci']
        print(f'{label:10} success={report["deal_success_rate"]:.1%} (95% CI {ci[0]:.0%}-{ci[1]:.0%}) '
              f'revenue={report["avg_normalized_revenue_all"]:.3f} '
              f'reward={report["avg_seller_reward"]:+.2f} turns={report["avg_turns"]:.2f} '
              f'fallback_turns={report["fallback_seller_turns"]} errors={report["errored_episodes"]}'
              if report['completed_episodes'] else f'{label:10} ALL {len(records)} EPISODES ERRORED')
    if episodes < RELIABLE_EPISODES:
        print(f'NOTE: {episodes} episodes per buyer type is too few for reliable comparisons.')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    csv_path = path.with_suffix('.csv')
    with csv_path.open('w', newline='', encoding='utf-8') as file:
        fields = ['policy', 'buyer', 'item_id', 'title', 'list_price', 'seed', 'outcome', 'deal',
                  'final_price', 'normalized_price', 'reward', 'turns', 'fallback_seller_turns',
                  'avg_candidates', 'avg_distinct_replies', 'error']
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for r in episode_rows:
            writer.writerow({**{k: r[k] for k in fields if k in r},
                             'avg_candidates': mean(r['candidate_counts']),
                             'avg_distinct_replies': mean(r['distinct_replies'])})
    # Full transcripts and seller actions, one JSON line per episode (for later analysis).
    transcript_path = path.with_suffix('.transcripts.jsonl')
    with transcript_path.open('w', encoding='utf-8') as file:
        for r in episode_rows:
            keep = ('policy', 'buyer', 'item_id', 'title', 'list_price', 'seed', 'outcome', 'deal',
                    'normalized_price', 'reward', 'turns', 'fallback_seller_turns', 'candidate_counts',
                    'distinct_replies', 'actionable_counts', 'sampling_stats', 'transcript',
                    'seller_actions', 'error')
            file.write(json.dumps({k: r.get(k) for k in keep}, ensure_ascii=False) + '\n')
    print('Metrics saved:', path, ',', csv_path, 'and', transcript_path)
    return result
