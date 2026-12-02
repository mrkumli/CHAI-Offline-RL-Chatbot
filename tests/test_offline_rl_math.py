"""Checks that the offline RL maths matches the CHAI paper (Verma et al., NAACL 2022, Sec. 4.1).

These tests use small hand-made numbers, so they need no dataset, GPT-2 or checkpoint.
"""
import math
import torch
from torch.distributions import Normal

from config import seed_everything
from data.preprocess import PRICE_TOKEN
from models.q_network import QNetwork, soft_update
from rl.prop import prop_target, candidates
from rl.cql import cql_regularizer, cql_loss
from rl.brac import PricePrior, actor_loss, expected_target

GAMMA = 0.9


# ---------- Q-network ----------

def test_q_network_gives_one_value_per_action():
    q = QNetwork(feature_dim=12)
    out = q(torch.randn(7, 12))
    assert out.shape == (7,)


def test_soft_update_tau_one_copies_and_tau_zero_keeps():
    online, target = QNetwork(4), QNetwork(4)
    before = [p.clone() for p in target.parameters()]
    soft_update(target, online, tau=0.0)
    assert all(torch.equal(a, b) for a, b in zip(before, target.parameters()))
    soft_update(target, online, tau=1.0)
    assert all(torch.allclose(a, b) for a, b in zip(online.parameters(), target.parameters()))


def test_same_seed_gives_same_initial_network():
    seed_everything()
    a = QNetwork(8).state_dict()
    seed_everything()
    b = QNetwork(8).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


# ---------- Bellman targets and terminal states ----------

def test_terminal_target_is_only_the_reward():
    # A finished deal has no future: target = r, whatever the next Q values are.
    t = prop_target(5.0, True, torch.tensor([100.0, 200.0]), GAMMA)
    assert float(t) == 5.0
    t = expected_target(-20.0, True, torch.tensor([100.0, 200.0]), GAMMA)
    assert float(t) == -20.0


def test_prop_target_uses_max_over_proposals():
    # CHAI-prop: r + gamma * max_i Q(s', a_i)
    t = prop_target(1.0, False, torch.tensor([2.0, 9.0, 4.0]), GAMMA)
    assert math.isclose(float(t), 1.0 + GAMMA * 9.0, rel_tol=1e-6)


def test_brac_target_uses_average_not_max():
    # CHAI-BRAC: r + gamma * E[Q(s', a')], estimated by the mean of the samples
    t = expected_target(1.0, False, torch.tensor([2.0, 9.0, 4.0]), GAMMA)
    assert math.isclose(float(t), 1.0 + GAMMA * 5.0, rel_tol=1e-6)


# ---------- CQL penalty ----------

def test_cql_regularizer_is_never_negative():
    torch.manual_seed(0)
    for _ in range(50):
        reg = cql_regularizer(torch.randn(10) * 5, torch.randn(()) * 5)
        assert float(reg) >= -1e-6


def test_cql_pushes_unseen_actions_down_and_logged_action_up():
    proposals = torch.tensor([3.0, 4.0], requires_grad=True)
    logged = torch.tensor(1.0, requires_grad=True)
    cql_regularizer(proposals, logged).backward()
    # Gradient descent subtracts the gradient: positive -> value goes down.
    assert (proposals.grad > 0).all()
    assert logged.grad < 0


def test_cql_stops_pushing_when_logged_action_already_dominates():
    # If the logged action already has by far the highest Q, CQL should stop raising it.
    proposals = torch.tensor([0.0, 0.0])
    logged = torch.tensor(30.0, requires_grad=True)
    cql_regularizer(proposals, logged).backward()
    assert abs(float(logged.grad)) < 1e-6


def test_cql_alpha_zero_gives_plain_bellman_loss():
    loss = cql_loss(torch.tensor(2.5), torch.tensor([1.0, 3.0]), torch.tensor(0.5), alpha=0.0)
    assert float(loss) == 2.5


# ---------- BRAC behaviour regularisation ----------

def test_brac_kl_is_zero_when_policy_matches_prior():
    d = Normal(torch.tensor([0.8]), torch.tensor([0.1]))
    loss = actor_loss(torch.zeros(1), d, Normal(torch.tensor([0.8]), torch.tensor([0.1])), beta=1.0)
    assert abs(float(loss)) < 1e-6


def test_brac_kl_penalises_prices_far_from_prior():
    prior = Normal(torch.tensor([0.8]), torch.tensor([0.1]))
    near = actor_loss(torch.zeros(1), Normal(torch.tensor([0.82]), torch.tensor([0.1])), prior, beta=1.0)
    far = actor_loss(torch.zeros(1), Normal(torch.tensor([0.3]), torch.tensor([0.1])), prior, beta=1.0)
    assert float(far) > float(near)


def test_price_prior_mean_is_linear_in_previous_offer():
    # Fake seller offers that follow price = 0.1 + 0.8 * previous price exactly.
    rows = [{'state': {'last_price': p}, 'action': {'kind': 'offer', 'price': 0.1 + 0.8 * p}}
            for p in (0.5, 0.7, 0.9, 1.0)]
    prior = PricePrior.fit(rows)
    mean = prior.distribution(torch.tensor(0.6)).mean
    assert math.isclose(float(mean), 0.1 + 0.8 * 0.6, rel_tol=1e-4)


# ---------- Candidate actions ----------

class FakeGenerator:
    def __init__(self, replies):
        self.replies = replies

    def sample(self, state, n):
        return self.replies[:n]


def test_identical_accepts_count_as_one_action():
    gen = FakeGenerator([{'kind': 'accept', 'text': 'accept'}] * 5)
    acts = candidates({'last_price': 0.9}, gen, 5, 5, price_sampler=lambda: 0.8)
    assert len(acts) == 1


def test_price_reply_gets_one_action_per_price():
    prices = iter([0.70, 0.75, 0.80, 0.85, 0.90])
    gen = FakeGenerator([{'kind': 'message', 'text': f'How about {PRICE_TOKEN}?'}])
    acts = candidates({'last_price': 0.9}, gen, 1, 5, price_sampler=lambda: next(prices))
    assert len(acts) == 5
