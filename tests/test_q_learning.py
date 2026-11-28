"""Phase 3 tests: Q-network, Bellman targets, CQL, BRAC, action selection, checkpoints.

All tests use the hashed encoder, small hand-made tensors or a fake GPT-2, so they
run in seconds without real model weights. They check that our formulas and data
flow are correct, not that a trained critic is good.
"""
import math

import numpy as np
import pytest
import torch
from torch.distributions import Normal, kl_divergence

import training.train_q as train_q_module
from config import GAMMA, LM_LENGTH, REJECTION_REWARD, SUCCESS_MULTIPLIER, seed_everything
from data.fixture import make_fixture
from data.preprocess import prepare, read_jsonl, transitions_for_dialogue
from models.generator import TemplateGenerator
from models.q_network import QNetwork, soft_update
from rl.brac import PricePolicy, PricePrior, actor_loss, expected_target
from rl.cql import cql_loss, cql_regularizer
from rl.features import FeatureBuilder, GPT2Encoder, HashedEncoder
from rl.prop import candidates, prop_target
from training.train_q import QAgent, train_q

STATE = {'title': 'Desk', 'description': 'Oak desk.', 'list_price': 100., 'last_price': .8,
         'last_type': 'offer',
         'history': [{'role': 'buyer', 'kind': 'offer', 'text': 'offer', 'price': .8}]}


# ---------------------------------------------------------------- Q-network

def test_q_network_forward_pass_gives_one_value_per_candidate():
    net = QNetwork(feature_dim=30)
    out = net(torch.randn(7, 30))
    assert out.shape == (7,)  # one scalar Q(s, a) per (state, action) row
    assert out.dtype == torch.float32


def test_feature_layout_and_q_output_dimensions():
    features = FeatureBuilder(HashedEncoder(dim=16))
    assert features.dim == 2 * 16 + 10
    actions = [{'kind': 'offer', 'text': 'offer', 'price': .9},
               {'kind': 'message', 'text': 'It is solid oak.', 'price': None},
               {'kind': 'accept', 'text': 'accept', 'price': .8}]
    x = features.pairs(STATE, actions)
    assert x.shape == (3, features.dim)
    d = 16
    # [s_embed(d), s_price, s_type(4), a_embed(d), a_price, a_type(4)]
    assert torch.allclose(x[:, d], torch.tensor(.8))  # state price = last offer
    assert x[0, d + 1:d + 5].tolist() == [0, 1, 0, 0]  # state type one-hot = 'offer'
    assert x[0, 2 * d + 5].item() == pytest.approx(.9)  # action price
    assert x[1, 2 * d + 5].item() == 0.0  # message without a price
    assert x[2, 2 * d + 6:].tolist() == [0, 0, 1, 0]  # action type one-hot = 'accept'
    assert QNetwork(features.dim)(x).shape == (3,)


def test_identical_actions_have_identical_features_and_q_values():
    features = FeatureBuilder(HashedEncoder(dim=16))
    net = QNetwork(features.dim)
    a = {'kind': 'message', 'text': 'Would [PRICE] work?', 'price': .9}
    x = features.pairs(STATE, [a, dict(a), dict(a, price=.7)])
    assert torch.equal(x[0], x[1])  # bit-identical inputs
    assert not torch.equal(x[0], x[2])  # only the price differs
    # Same input row -> same Q. (Inside one batch, BLAS may round rows differently in
    # the last bits depending on threading, so compare with a float tolerance.)
    with torch.no_grad():
        q = net(x)
        assert net(x[0:1]).item() == net(x[1:2]).item()
    assert torch.allclose(q[0], q[1], atol=1e-6)


def test_soft_update_moves_target_by_tau():
    online, target = QNetwork(4), QNetwork(4)
    w_target = target.net[0].weight.clone()
    soft_update(target, online, tau=.05)
    expected = .95 * w_target + .05 * online.net[0].weight
    assert torch.allclose(target.net[0].weight, expected)


# ---------------------------------------------------------------- Bellman targets

def test_prop_target_uses_max_over_next_candidates():
    next_q = torch.tensor([1.0, 4.0, -2.0])
    assert prop_target(0.0, False, next_q, GAMMA).item() == pytest.approx(GAMMA * 4.0)
    assert prop_target(1.5, False, next_q, .5).item() == pytest.approx(1.5 + .5 * 4.0)


def test_terminal_target_is_reward_only():
    next_q = torch.tensor([100.0])
    assert prop_target(-20.0, True, next_q, GAMMA).item() == -20.0
    assert expected_target(8.0, True, next_q, GAMMA).item() == 8.0


def test_brac_target_uses_mean_not_max():
    next_q = torch.tensor([1.0, 4.0, -2.0])
    assert expected_target(0.0, False, next_q, GAMMA).item() == pytest.approx(GAMMA * 1.0)


def test_terminal_transitions_and_rewards_from_dialogues():
    def dialogue(final):
        events = [{'role': 'buyer', 'kind': 'offer', 'text': 'offer', 'price': .8},
                  {'role': 'seller', 'kind': final, 'text': final, 'price': None}]
        return {'title': 'Desk', 'description': '', 'list_price': 100., 'events': events}
    accept = transitions_for_dialogue(dialogue('accept'), 'a')[-1]
    reject = transitions_for_dialogue(dialogue('reject'), 'r')[-1]
    assert accept['done'] and accept['reward'] == pytest.approx(SUCCESS_MULTIPLIER * .8)
    assert reject['done'] and reject['reward'] == REJECTION_REWARD
    # The logged accept carries the price on the table, exactly like candidate accepts.
    assert accept['action']['price'] == pytest.approx(.8)
    assert candidates(accept['state'], _FixedGenerator(['accept']), 1, 1)[0]['price'] == pytest.approx(.8)


# ---------------------------------------------------------------- CQL

def test_cql_penalty_is_logsumexp_of_proposals_minus_logged_q():
    proposals = torch.tensor([1.0, 2.0, 3.0])
    logged = torch.tensor(2.5)
    expected = math.log(math.exp(1) + math.exp(2) + math.exp(3)) - 2.5
    assert cql_regularizer(proposals, logged).item() == pytest.approx(expected, rel=1e-5)


def test_cql_loss_adds_alpha_times_penalty_to_td_loss():
    proposals, logged, td = torch.tensor([1.0, 2.0]), torch.tensor(0.5), torch.tensor(3.0)
    penalty = cql_regularizer(proposals, logged)
    assert cql_loss(td, proposals, logged, alpha=0.0).item() == pytest.approx(3.0)
    assert cql_loss(td, proposals, logged, alpha=2.0).item() == pytest.approx(3.0 + 2 * penalty.item())


def test_cql_gradient_pushes_proposals_down_and_logged_action_up():
    proposals = torch.tensor([1.0, 2.0], requires_grad=True)
    logged = torch.tensor(1.5, requires_grad=True)
    cql_regularizer(proposals, logged).backward()
    assert (proposals.grad > 0).all()  # minimizing lowers proposal Q-values
    assert logged.grad.item() == -1.0  # and raises the dataset action's Q-value


# ---------------------------------------------------------------- BRAC

def test_brac_prior_fits_linear_mean_and_std():
    rows = [{'state': {'last_price': p}, 'action': {'kind': 'offer', 'price': .1 + .8 * p}}
            for p in np.linspace(.5, 1., 20)]
    prior = PricePrior.fit(rows)
    assert prior.mean_coeff.tolist() == pytest.approx([.1, .8], abs=1e-5)
    # Perfect fit -> zero residual; distribution() floors the std at 0.03.
    assert prior.distribution(torch.tensor(.9)).stddev.item() == pytest.approx(.03)


def test_brac_actor_loss_is_minus_q_plus_beta_kl():
    policy, prior = Normal(torch.tensor(.8), torch.tensor(.1)), Normal(torch.tensor(.7), torch.tensor(.2))
    q = torch.tensor([2.0, 4.0])
    kl = (math.log(.2 / .1) + (.1 ** 2 + (.8 - .7) ** 2) / (2 * .2 ** 2) - .5)  # analytic Gaussian KL
    assert kl_divergence(policy, prior).item() == pytest.approx(kl, rel=1e-5)
    assert actor_loss(q, policy, prior, beta=0.5).item() == pytest.approx(-3.0 + .5 * kl, rel=1e-5)
    same = Normal(torch.tensor(.7), torch.tensor(.2))
    assert actor_loss(q, same, prior, beta=10.).item() == pytest.approx(-3.0)  # KL = 0


def test_brac_actor_is_updated_on_every_transition(tmp_path, monkeypatch):
    raw = make_fixture(tmp_path / 'raw')
    prepare(raw, tmp_path / 'data')
    rows = read_jsonl(tmp_path / 'data' / 'train_transitions.jsonl')
    calls = []
    original = train_q_module.actor_loss
    monkeypatch.setattr(train_q_module, 'actor_loss', lambda *a: calls.append(1) or original(*a))
    train_q('brac', TemplateGenerator(), episodes=1, output=tmp_path / 'q.pt',
            train_file=tmp_path / 'data' / 'train_transitions.jsonl', n_replies=2, n_prices=2)
    assert len(calls) == len(rows)  # not only the rows whose logged action was an offer
    assert sum(r['action']['kind'] == 'offer' for r in rows) < len(rows)


def test_brac_price_policy_outputs_valid_gaussian():
    dist = PricePolicy(state_feature_dim=12).distribution(torch.randn(5, 12))
    assert ((dist.mean >= .1) & (dist.mean <= 1.5)).all() and (dist.stddev >= .03).all()


# ---------------------------------------------------------------- candidate selection

class _FixedGenerator:
    def __init__(self, texts):
        self.texts = texts

    def sample(self, state, n=5):
        return [{'kind': t if t in ('offer', 'accept', 'reject') else 'message', 'text': t}
                for t in self.texts[:n]]


def _tiny_checkpoint(tmp_path, with_scaler=True):
    features = FeatureBuilder(HashedEncoder())
    obj = {'method': 'prop', 'encoder': 'hashed', 'feature_dim': features.dim,
           'q': QNetwork(features.dim).state_dict(), 'actor': None, 'prior': None, 'train_examples': 0}
    if with_scaler:
        obj['embed_mean'] = torch.full((128,), .5)
        obj['embed_std'] = torch.full((128,), 2.)
    path = tmp_path / 'q.pt'
    torch.save(obj, path)
    return path


def test_selection_samples_from_softmax_of_q(tmp_path):
    agent = QAgent(_tiny_checkpoint(tmp_path), _FixedGenerator(['Hi.', 'It is new.', 'Yes.']))
    agent.q = lambda x: torch.tensor([0.0, 5.0, 0.0])  # stub critic with known values
    seed_everything(0)
    picks = [agent.decide(STATE, n_replies=3, n_prices=1)[0]['text'] for _ in range(400)]
    expected = math.exp(5) / (math.exp(5) + 2)  # p(a|s) proportional to exp(Q)
    assert picks.count('It is new.') / 400 == pytest.approx(expected, abs=.03)


def test_flat_q_values_give_near_uniform_choice(tmp_path):
    agent = QAgent(_tiny_checkpoint(tmp_path), _FixedGenerator(['Hi.', 'It is new.', 'Yes.']))
    agent.q = lambda x: torch.tensor([2.51, 2.52, 2.53])  # like the historical critics
    seed_everything(0)
    picks = [agent.decide(STATE, n_replies=3, n_prices=1)[0]['text'] for _ in range(600)]
    assert all(picks.count(t) / 600 == pytest.approx(1 / 3, abs=.06) for t in ('Hi.', 'It is new.', 'Yes.'))


# ---------------------------------------------------------------- checkpoints and features

def test_checkpoint_round_trip_restores_weights_and_scaler(tmp_path):
    raw = make_fixture(tmp_path / 'raw')
    prepare(raw, tmp_path / 'data')
    path = train_q('cql', TemplateGenerator(), episodes=1, output=tmp_path / 'q_cql.pt',
                   train_file=tmp_path / 'data' / 'train_transitions.jsonl', n_replies=2, n_prices=2)
    saved = torch.load(path, weights_only=True)
    agent = QAgent(path, TemplateGenerator())
    for key, value in saved['q'].items():
        assert torch.equal(agent.q.state_dict()[key], value)
    assert np.array_equal(agent.features.embed_mean, saved['embed_mean'].numpy())
    assert np.array_equal(agent.features.embed_std, saved['embed_std'].numpy())


def test_old_checkpoint_without_scaler_still_loads(tmp_path):
    agent = QAgent(_tiny_checkpoint(tmp_path, with_scaler=False), TemplateGenerator())
    assert agent.features.embed_mean is None  # raw embeddings, as it was trained


def test_checkpoint_with_wrong_feature_size_is_rejected(tmp_path):
    path = _tiny_checkpoint(tmp_path)
    obj = torch.load(path, weights_only=True)
    obj['feature_dim'] = 999
    torch.save(obj, path)
    with pytest.raises(ValueError, match='Encoder dimensions changed'):
        QAgent(path, TemplateGenerator())


def test_scaler_standardizes_training_state_embeddings():
    features = FeatureBuilder(HashedEncoder(dim=16))
    states = [dict(STATE, title=f'Desk {i}', description=f'oak {i} chair {i % 3}') for i in range(30)]
    features.fit_scaler(states)
    z = np.stack([features.state_features(s)[:16] for s in states])
    assert np.allclose(z.mean(axis=0), 0, atol=1e-5)
    varying = features.embed_std > 1e-2  # dimensions not hit by the std floor
    assert np.allclose(z.std(axis=0)[varying], 1, atol=1e-4)


class _FakeTokenizer:
    def __call__(self, text, **_):
        ids = torch.arange(len(text.split())).unsqueeze(0)  # one id per word
        return {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}


class _FakeTransformer:
    def __call__(self, input_ids, attention_mask):
        self.seen = input_ids
        hidden = input_ids.unsqueeze(-1).float().repeat(1, 1, 3)  # hidden state = token id
        return type('Out', (), {'last_hidden_state': hidden})


def test_gpt2_encoder_keeps_the_end_of_long_texts():
    fake = type('Gen', (), {})()
    fake.model = type('M', (), {'transformer': _FakeTransformer()})()
    fake.tokenizer, fake.device, fake.hidden_size = _FakeTokenizer(), 'cpu', 3
    encoder = GPT2Encoder(fake)
    words = 400  # longer than LM_LENGTH = 256
    encoder.encode(' '.join(['w'] * words))
    seen = fake.model.transformer.seen[0].tolist()
    assert len(seen) == LM_LENGTH and seen[-1] == words - 1  # the candidate reply survives
