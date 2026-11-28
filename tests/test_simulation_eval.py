"""Phase 4 tests: buyer agents, negotiation loop, rewards, evaluation metrics.

Sellers here are scripted or use the template generator, so these tests check the
simulator and the metric arithmetic, not how good any trained policy is.
"""
import csv
import json
import math

import pytest

from config import REJECTION_REWARD, SIM_MAX_TURNS, SUCCESS_MULTIPLIER
from data.fixture import make_fixture
from data.preprocess import prepare, read_jsonl
from evaluation.evaluate import evaluate, make_scenarios, std_error, summarize, wilson_interval
from models.generator import TemplateGenerator
from simulation.buyers import BUYER_STYLES, make_buyer
from simulation.environment import LMSeller, RuleSeller, seller_reward, simulate
from training.train_q import QAgent, train_q


class Script:
    """Seller that plays a fixed list of actions, then chats."""
    def __init__(self, *actions):
        self.actions = list(actions)
        self.states = []

    def decide(self, state, **_):
        self.states.append(state)
        action = self.actions.pop(0) if self.actions else {'kind': 'message', 'text': 'Nice weather.', 'price': None}
        return dict(action), []


def offer(price):
    return {'kind': 'offer', 'text': 'offer', 'price': price}


ACCEPT = {'kind': 'accept', 'text': 'accept', 'price': None}
REJECT = {'kind': 'reject', 'text': 'reject', 'price': None}


# ---------------------------------------------------------------- buyers

def test_three_buyers_have_distinct_parameters():
    assert set(BUYER_STYLES) == {'cooperative', 'stingy', 'sensitive'}
    budgets = {s: make_buyer(s).reservation for s in BUYER_STYLES}
    assert budgets['stingy'] < budgets['sensitive'] < budgets['cooperative']
    walk = {s: make_buyer(s).walk_away * make_buyer(s).reservation for s in BUYER_STYLES}
    assert walk['sensitive'] < walk['stingy'] < walk['cooperative']  # absolute walk-away prices
    for style in BUYER_STYLES:
        buyer = make_buyer(style)
        assert buyer.first_offer() <= buyer.reservation


@pytest.mark.parametrize('style', list(BUYER_STYLES))
def test_buyer_never_counters_at_or_above_the_ask_or_above_budget(style):
    for ask in [x / 100 for x in range(40, 160)]:
        buyer = make_buyer(style)
        previous = buyer.bid
        for proposal in range(1, buyer.patience + 1):
            reply, bid = buyer.reply(ask, proposal)
            if reply != 'offer':
                break
            assert bid < ask and bid <= buyer.reservation and bid >= previous
            previous = bid


def test_buyer_accepts_cheap_rejects_greedy_and_runs_out_of_patience():
    buyer = make_buyer('cooperative')
    assert buyer.reply(.80, 1) == ('accept', .80)  # below its current bid: take it
    assert make_buyer('cooperative').reply(1.40, 1) == ('reject', None)  # > 1.30 x 1.02
    patient = make_buyer('stingy')
    replies = [patient.reply(.90, n)[0] for n in range(1, patient.patience + 1)]
    assert replies == ['offer'] * (patient.patience - 1) + ['reject']


def test_price_sensitive_buyer_walks_away_where_others_negotiate():
    ask = 1.0  # list price
    assert make_buyer('sensitive').reply(ask, 1) == ('reject', None)  # 1.0 > 1.10 x 0.88
    assert make_buyer('stingy').reply(ask, 1)[0] == 'offer'
    assert make_buyer('cooperative').reply(ask, 1)[0] == 'offer'


# ---------------------------------------------------------------- negotiation completion

def test_seller_accept_closes_deal_at_buyer_offer():
    run = simulate(Script(ACCEPT), 'cooperative', list_price=200.)
    assert run['outcome'] == 'seller_accepted' and run['deal']
    assert run['final_price'] == pytest.approx(.85 * 200)
    assert run['reward'] == pytest.approx(SUCCESS_MULTIPLIER * .85) and run['turns'] == 1


def test_buyer_accepts_reasonable_offer():
    run = simulate(Script(offer(.88)), 'cooperative', list_price=100.)
    assert run['outcome'] == 'buyer_accepted' and run['normalized_price'] == pytest.approx(.88)
    assert run['reward'] == pytest.approx(8.8)


def test_counteroffers_then_deal():
    run = simulate(Script(offer(.98), offer(.96)), 'cooperative')
    # .98 > next bid .91 -> counter .91; .96 <= next bid .97 -> accept .96
    assert run['outcome'] == 'buyer_accepted' and run['normalized_price'] == pytest.approx(.96)
    assert 'How about $91.00?' in [text for role, text in run['transcript'] if role == 'buyer']


@pytest.mark.parametrize('seller,style,outcome', [
    (Script(REJECT), 'cooperative', 'seller_rejected'),
    (Script(offer(1.5)), 'cooperative', 'buyer_rejected'),       # greedy ask
    (Script(*[offer(.95)] * 10), 'stingy', 'buyer_rejected'),    # out of patience
    (Script(), 'cooperative', 'timeout'),                        # only chat
])
def test_failed_negotiations_are_labelled_and_penalized(seller, style, outcome):
    run = simulate(seller, style)
    assert run['outcome'] == outcome and not run['deal'] and run['final_price'] is None
    assert run['reward'] == REJECTION_REWARD
    if outcome == 'timeout':
        assert run['turns'] == SIM_MAX_TURNS


def test_buyer_turn_formats_and_item_description_reach_the_seller():
    seller = Script(offer(.98))  # then chat
    simulate(seller, 'cooperative', title='Oak desk', description='Solid oak, pickup only.', max_turns=3)
    first, after_counter, after_chat = seller.states
    assert first['description'] == 'Solid oak, pickup only.'
    assert first['history'][-1] == {'role': 'buyer', 'kind': 'message',
                                    'text': 'Hi! Would you take [PRICE] for it?', 'price': .85}
    assert after_counter['history'][-1]['kind'] == 'message' and after_counter['last_price'] == pytest.approx(.91)
    # After plain chat the buyer restates its bid as a formal offer.
    final = after_chat['history'][-1]
    assert (final['kind'], final['text']) == ('offer', 'offer') and final['price'] == pytest.approx(.91)


def test_rule_seller_behaviour_per_buyer():
    assert simulate(RuleSeller(), 'cooperative')['outcome'] == 'seller_accepted'  # bid .85 >= .82
    assert simulate(RuleSeller(), 'stingy')['outcome'] == 'buyer_rejected'  # floor .78 > budget .74


# ---------------------------------------------------------------- rewards

def test_reward_follows_paper_and_is_normalized_by_list_price():
    assert seller_reward(True, 45., 50.) == seller_reward(True, 450., 500.) == pytest.approx(9.0)
    assert seller_reward(False, None, 100.) == REJECTION_REWARD == -20.0
    run_cheap = simulate(Script(offer(.9)), 'cooperative', list_price=10.)
    run_dear = simulate(Script(offer(.9)), 'cooperative', list_price=1000.)
    assert run_cheap['reward'] == pytest.approx(run_dear['reward'])


# ---------------------------------------------------------------- metrics

def _record(outcome, price=None, reward=None, turns=2, buyer='cooperative', candidates=()):
    deal = outcome in ('seller_accepted', 'buyer_accepted')
    return {'outcome': outcome, 'deal': deal, 'final_price': price * 100 if deal else None,
            'normalized_price': price if deal else None, 'reward': reward if reward is not None else (10 * price if deal else -20),
            'turns': turns, 'buyer': buyer, 'fallback_seller_turns': 0,
            'candidate_counts': list(candidates), 'distinct_replies': list(candidates),
            'actionable_counts': [1] * len(candidates), 'seller_utterances': ['a', 'b'][:turns]}


def test_summary_metrics_are_computed_correctly():
    records = [_record('buyer_accepted', .9, candidates=(3, 1)), _record('seller_accepted', .7, candidates=(5,)),
               _record('timeout', turns=6), _record('buyer_rejected', turns=3)]
    s = summarize(records)
    assert s['deal_success_rate'] == .5
    assert s['avg_normalized_revenue_all'] == pytest.approx((.9 + .7) / 4)  # failures count 0
    assert s['avg_normalized_price_on_success'] == pytest.approx(.8)
    assert s['avg_seller_reward'] == pytest.approx((9 + 7 - 20 - 20) / 4)
    assert s['avg_turns'] == pytest.approx(13 / 4)
    assert s['outcomes'] == {'seller_accepted': 1, 'buyer_accepted': 1, 'seller_rejected': 0,
                             'buyer_rejected': 1, 'timeout': 1}
    assert s['avg_candidate_actions_per_turn'] == pytest.approx(3) and s['single_candidate_turn_rate'] == pytest.approx(1 / 3)


def test_confidence_interval_and_standard_error():
    low, high = wilson_interval(10, 15)  # 66.7% success on 15 episodes
    assert low == pytest.approx(.417, abs=1e-3) and high == pytest.approx(.848, abs=1e-3)
    assert std_error([1., 3.]) == pytest.approx(1.0)
    assert std_error([5.]) is None


def test_errored_episodes_are_counted_not_dropped():
    records = [_record('buyer_accepted', .9), {**_record('timeout'), 'outcome': 'error', 'reward': None}]
    s = summarize(records)
    assert s['episodes'] == 2 and s['errored_episodes'] == 1 and s['completed_episodes'] == 1


# ---------------------------------------------------------------- full evaluation

@pytest.fixture
def fixture_setup(tmp_path):
    raw = make_fixture(tmp_path / 'raw')
    prepare(raw, tmp_path / 'data')
    for method in ('prop', 'cql', 'brac'):
        train_q(method, TemplateGenerator(), episodes=1, max_train=12, n_replies=2, n_prices=2,
                output=tmp_path / f'q_{method}.pt', train_file=tmp_path / 'data' / 'train_transitions.jsonl')
    dialogues = read_jsonl(tmp_path / 'data' / 'test_dialogues.jsonl')
    return tmp_path, dialogues


def five_policies(folder):
    gen = TemplateGenerator()
    policies = {'rule': RuleSeller(), 'lm': LMSeller(gen)}
    policies.update({m: QAgent(folder / f'q_{m}.pt', gen) for m in ('prop', 'cql', 'brac')})
    return policies


def test_evaluation_runs_all_five_policies_and_saves_json_and_csv(fixture_setup):
    folder, dialogues = fixture_setup
    result = evaluate(five_policies(folder), dialogues, episodes=2, output=folder / 'eval.json',
                      n_replies=3, n_prices=2, seed=7)
    assert list(result['policies']) == ['rule', 'lm', 'prop', 'cql', 'brac']
    for report in result['policies'].values():
        assert report['episodes'] == report['completed_episodes'] == 6 and report['errored_episodes'] == 0
        assert sum(report['outcomes'].values()) == 6
        assert set(report['by_buyer']) == set(BUYER_STYLES)
    assert result['policies']['rule']['avg_candidate_actions_per_turn'] is None  # no candidates
    assert result['policies']['lm']['avg_candidate_actions_per_turn'] >= 1
    saved = json.loads((folder / 'eval.json').read_text())
    assert saved['metadata']['base_seed'] == 7 and 'reliability_note' in saved['metadata']
    rows = list(csv.DictReader((folder / 'eval.csv').open()))
    assert len(rows) == 5 * 6
    # Every policy played exactly the same scenarios.
    by_policy = {p: [(r['buyer'], r['item_id'], r['seed']) for r in rows if r['policy'] == p]
                 for p in result['policies']}
    assert len({tuple(v) for v in by_policy.values()}) == 1


def test_evaluation_is_reproducible_with_the_same_seed(fixture_setup):
    folder, dialogues = fixture_setup
    first = evaluate(five_policies(folder), dialogues, 2, folder / 'a.json', 3, 2, seed=11)
    second = evaluate(five_policies(folder), dialogues, 2, folder / 'b.json', 3, 2, seed=11)
    assert first == second
    assert (folder / 'a.csv').read_text() == (folder / 'b.csv').read_text()
    seeds = {s['seed'] for s in make_scenarios(dialogues, 2, 12)}
    assert seeds.isdisjoint({s['seed'] for s in make_scenarios(dialogues, 2, 5000)})


def test_failing_episode_is_reported_not_skipped(fixture_setup):
    folder, dialogues = fixture_setup

    class Flaky:
        calls = 0

        def decide(self, state, **_):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError('simulated generator crash')
            return dict(ACCEPT), []

    result = evaluate({'flaky': Flaky()}, dialogues, 1, folder / 'f.json', seed=3)
    report = result['policies']['flaky']
    assert report['episodes'] == 3 and report['errored_episodes'] == 1 and report['completed_episodes'] == 2
    rows = list(csv.DictReader((folder / 'f.csv').open()))
    assert [r['outcome'] for r in rows].count('error') == 1
    assert 'simulated generator crash' in [r['error'] for r in rows if r['outcome'] == 'error'][0]


def test_wilson_interval_contains_rate():
    for k, n in [(0, 5), (5, 5), (3, 15)]:
        low, high = wilson_interval(k, n)
        assert low <= k / n <= high and 0 <= low and high <= 1
    assert not math.isnan(wilson_interval(0, 1)[0])
