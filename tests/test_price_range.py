"""The 'wide' price range lets the seller ask more than the buyer already offered."""
import random

import pytest

import config
from models.generator import TemplateGenerator
from rl.prop import candidates, wide_price_proposals
from simulation.environment import LMSeller, simulate


def asked_prices(actions):
    """Prices the seller would ASK (accepting takes the buyer's price, so it is left out)."""
    return [a['price'] for a in actions if a['kind'] != 'accept' and a['price'] is not None]


def state_with(history, last_price):
    return {'title': 'Desk', 'description': 'A desk.', 'list_price': 100.0,
            'history': history, 'last_price': last_price, 'last_type': history[-1]['kind']}


def test_first_turn_ranges_from_buyer_offer_up_to_list_price():
    random.seed(0)
    state = state_with([{'role': 'buyer', 'kind': 'message', 'text': 'hi', 'price': .6}], .6)
    prices = wide_price_proposals(state, count=200)
    assert min(prices) >= .6 and max(prices) <= 1.0
    assert max(prices) > .9  # really reaches up toward the list price


def test_later_turn_stays_between_buyer_offer_and_previous_ask():
    random.seed(0)
    history = [{'role': 'buyer', 'kind': 'message', 'text': 'hi', 'price': .6},
               {'role': 'seller', 'kind': 'offer', 'text': 'offer', 'price': .9},
               {'role': 'buyer', 'kind': 'message', 'text': 'more?', 'price': .7}]
    prices = wide_price_proposals(state_with(history, .7), count=200)
    assert min(prices) >= .7 and max(prices) <= .9


def test_seller_ask_below_buyer_offer_collapses_to_buyer_offer():
    history = [{'role': 'seller', 'kind': 'offer', 'text': 'offer', 'price': .5},
               {'role': 'buyer', 'kind': 'message', 'text': 'ok', 'price': .7}]
    assert wide_price_proposals(state_with(history, .7), count=5) == [.7] * 5


def test_default_is_still_paper_range():
    assert config.PRICE_RANGE == 'paper'
    random.seed(0)
    state = state_with([{'role': 'buyer', 'kind': 'message', 'text': 'hi', 'price': .6}], .6)
    offers = asked_prices(candidates(state, TemplateGenerator(), 5, 5))
    assert offers and max(offers) <= .6


def test_wide_setting_is_used_by_candidates(monkeypatch):
    monkeypatch.setattr(config, 'PRICE_RANGE', 'wide')
    random.seed(0)
    state = state_with([{'role': 'buyer', 'kind': 'message', 'text': 'hi', 'price': .6}], .6)
    offers = asked_prices(candidates(state, TemplateGenerator(), 5, 5))
    assert offers and max(offers) > .6


def test_price_sampler_still_wins_over_wide_range(monkeypatch):
    """BRAC's learned price actor supplies its own prices in both modes."""
    monkeypatch.setattr(config, 'PRICE_RANGE', 'wide')
    state = state_with([{'role': 'buyer', 'kind': 'message', 'text': 'hi', 'price': .6}], .6)
    acts = candidates(state, TemplateGenerator(), 5, 2, price_sampler=lambda: .42)
    assert asked_prices(acts) and all(p == pytest.approx(.42) for p in asked_prices(acts))


def test_wide_seller_can_sell_above_buyer_first_offer(monkeypatch):
    monkeypatch.setattr(config, 'PRICE_RANGE', 'wide')
    random.seed(1)
    run = simulate(LMSeller(TemplateGenerator()), 'cooperative', list_price=100.)
    assert run['outcome'] in ('buyer_accepted', 'seller_accepted', 'buyer_rejected', 'seller_rejected', 'timeout')
    if run['deal']:
        assert run['final_price'] >= 85.0 - 1e-6  # never below the cooperative buyer's opening bid (0.85)
