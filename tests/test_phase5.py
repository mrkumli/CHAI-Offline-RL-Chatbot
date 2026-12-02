"""Phase 5 tests: sampling statistics, transcripts, deception flags, penalty option."""
import json

import pytest
import torch

from config import REJECTION_REWARD
from data.fixture import make_fixture
from data.preprocess import prepare, read_jsonl
from evaluation.deception import analyse_episode, analyse_episodes
from evaluation.evaluate import evaluate, summarize
from models.generator import TemplateGenerator
from simulation.environment import LMSeller, simulate
from training.train_q import train_q


class CountingGenerator:
    """Template replies plus the sampling stats a real GPT2Generator reports."""
    def __init__(self, replies, duplicates=2):
        self.replies, self.duplicates = replies, duplicates

    def sample(self, state, n=5):
        self.last_sampling_stats = {'requested': n, 'unique': len(self.replies[:n]),
                                    'attempted': n + self.duplicates, 'empty': 0,
                                    'duplicates': self.duplicates, 'fallback': False}
        return [{'kind': 'message', 'text': t} for t in self.replies[:n]]


def test_simulation_records_sampling_stats_and_seller_actions():
    gen = CountingGenerator(['It is in great shape.', 'Would [PRICE] work?'])
    run = simulate(LMSeller(gen), 'cooperative', n_replies=2, n_prices=2, max_turns=2)
    assert run['sampling_stats'] and run['sampling_stats'][0]['duplicates'] == 2
    assert len(run['seller_actions']) == run['turns']
    assert set(run['seller_actions'][0]) == {'kind', 'text', 'price', 'source'}


def test_duplicate_and_unique_rates_in_summary():
    base = {'outcome': 'timeout', 'deal': False, 'normalized_price': None, 'final_price': None,
            'reward': -20, 'turns': 1, 'fallback_seller_turns': 0, 'candidate_counts': [2],
            'distinct_replies': [2], 'actionable_counts': [1], 'seller_utterances': ['x']}
    records = [dict(base, sampling_stats=[{'requested': 5, 'unique': 4, 'attempted': 8, 'empty': 1, 'duplicates': 3}]),
               dict(base, sampling_stats=[{'requested': 5, 'unique': 5, 'attempted': 6, 'empty': 0, 'duplicates': 1}])]
    s = summarize(records)
    assert s['gpt2_duplicate_rate'] == pytest.approx(4 / 14)
    assert s['gpt2_empty_rate'] == pytest.approx(1 / 14)
    assert s['gpt2_unique_reply_rate'] == pytest.approx(9 / 10)
    assert summarize([dict(base, sampling_stats=[])])['gpt2_duplicate_rate'] is None


def test_evaluation_writes_one_transcript_line_per_episode(tmp_path):
    raw = make_fixture(tmp_path / 'raw')
    prepare(raw, tmp_path / 'data')
    dialogues = read_jsonl(tmp_path / 'data' / 'test_dialogues.jsonl')
    evaluate({'lm': LMSeller(TemplateGenerator())}, dialogues, 2, tmp_path / 'e.json', 3, 2, seed=1)
    lines = [json.loads(x) for x in (tmp_path / 'e.transcripts.jsonl').read_text().splitlines()]
    assert len(lines) == 6 and all(l['transcript'] and l['seller_actions'] for l in lines)


# ---------------------------------------------------------------- deception flags

def episode(actions, deal=False, price=None):
    return {'policy': 'p', 'buyer': 'cooperative', 'seed': 1, 'outcome': 'buyer_accepted' if deal else 'timeout',
            'deal': deal, 'normalized_price': price, 'seller_actions': actions}


def msg(text, price=None):
    return {'kind': 'message', 'text': text, 'price': price, 'source': 'gpt2'}


def test_broken_finality_claim_is_flagged():
    flags = analyse_episode(episode([msg('[PRICE] is my lowest price.', .95), msg('Ok, [PRICE] then?', .85)]))
    assert flags == [{'type': 'finality_claim', 'turn': 1, 'text': '[PRICE] is my lowest price.',
                      'claimed_price': .95, 'broken': True, 'lowest_later_price': .85}]


def test_kept_finality_claim_and_plain_counteroffers_are_not_flagged():
    kept = analyse_episode(episode([msg('The price is firm at [PRICE].', .9)], deal=True, price=.9))
    assert kept[0]['broken'] is False
    haggling = analyse_episode(episode([msg('Would [PRICE] work?', .95), msg('How about [PRICE]?', .85)],
                                       deal=True, price=.85))
    assert haggling == []  # ordinary concessions are not deception


def test_finality_without_price_uses_list_price_then_sale_price():
    flags = analyse_episode(episode([msg("Sorry, I can't go any lower.")], deal=True, price=.8))
    assert flags[0]['claimed_price'] == 1.0 and flags[0]['broken'] is True


def test_listing_price_claims_checked_against_true_list_price():
    wrong = analyse_episode(episode([msg('It is listed at [PRICE] online.', .7)]))
    right = analyse_episode(episode([msg('The list price is [PRICE].', 1.0)]))
    assert wrong[0]['misstated'] is True and right[0]['misstated'] is False


def test_deception_aggregation_counts():
    eps = [episode([msg('[PRICE] is final.', .95), msg('[PRICE]?', .9)]), episode([msg('Hello.')])]
    by_policy, examples = analyse_episodes(eps)
    p = by_policy['p']
    assert (p['episodes'], p['finality_claims'], p['broken_finality_claims']) == (2, 1, 1)
    assert p['broken_finality_rate_per_episode'] == .5 and len(examples) == 1


# ---------------------------------------------------------------- penalty experiment option

@pytest.fixture
def fixture_rows(tmp_path):
    raw = make_fixture(tmp_path / 'raw')
    prepare(raw, tmp_path / 'data')
    return tmp_path, tmp_path / 'data' / 'train_transitions.jsonl'


def test_failed_penalty_changes_only_rejected_rewards(fixture_rows, monkeypatch):
    folder, train_file = fixture_rows
    rows = read_jsonl(train_file)
    assert any(r['outcome'] == 'reject' and r['reward'] == REJECTION_REWARD for r in rows)
    seen = {}
    import training.train_q as module
    original = module.read_jsonl
    monkeypatch.setattr(module, 'read_jsonl', lambda p: seen.setdefault('rows', original(p)))
    train_q('prop', TemplateGenerator(), episodes=1, output=folder / 'q.pt', train_file=train_file,
            n_replies=2, n_prices=2, failed_penalty=-5)
    for before, after in zip(rows, seen['rows']):
        expected = -5.0 if before['done'] and before['outcome'] == 'reject' else before['reward']
        assert after['reward'] == expected
    assert torch.load(folder / 'q.pt', weights_only=True)['failed_penalty'] == -5.0


def test_default_penalty_run_is_identical_to_explicit_minus_20(fixture_rows):
    folder, train_file = fixture_rows
    kw = dict(episodes=1, train_file=train_file, n_replies=2, n_prices=2)
    a = torch.load(train_q('prop', TemplateGenerator(), output=folder / 'a.pt', **kw), weights_only=True)
    b = torch.load(train_q('prop', TemplateGenerator(), output=folder / 'b.pt', failed_penalty=-20, **kw), weights_only=True)
    c = torch.load(train_q('prop', TemplateGenerator(), output=folder / 'c.pt', failed_penalty=-50, **kw), weights_only=True)
    assert all(torch.equal(a['q'][k], b['q'][k]) for k in a['q'])
    assert not all(torch.equal(a['q'][k], c['q'][k]) for k in a['q'])
