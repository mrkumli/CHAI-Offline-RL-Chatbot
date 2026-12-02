"""Transparent, rule-based buyer agents. Not the original paper's evaluators.

All prices are fractions of the list price. Each buyer has five numbers:

    first_bid    opening offer
    reservation  the most it will ever pay
    step         how much it raises its bid after each seller proposal
    walk_away    leaves at once if the seller asks more than walk_away * reservation
    patience     how many seller proposals it listens to before giving up

How the three buyers differ:
    cooperative  high budget, opens high, raises quickly      -> deals are easy
    stingy       low budget, opens low, raises very slowly,
                 but keeps haggling even against high asks    -> needs a big seller concession
    sensitive    medium budget, but walks away at once if the
                 ask is more than 10% over its budget         -> punishes greedy asks

Absolute walk-away points: cooperative > 1.33, stingy > 1.11, sensitive > 0.97 of list.
"""
from dataclasses import dataclass, field

BUYER_STYLES = {
    #               first_bid reservation  step  walk_away patience
    'cooperative': dict(first_bid=.85, reservation=1.02, step=.06, walk_away=1.30, patience=5),
    'stingy': dict(first_bid=.62, reservation=.74, step=.015, walk_away=1.50, patience=5),
    'sensitive': dict(first_bid=.75, reservation=.88, step=.035, walk_away=1.10, patience=5),
}


@dataclass
class Buyer:
    style: str
    first_bid: float
    reservation: float
    step: float
    walk_away: float
    patience: int
    bid: float = field(init=False)  # the buyer's current standing offer

    def __post_init__(self):
        self.bid = min(self.first_bid, self.reservation)

    def first_offer(self):
        return self.bid

    def reply(self, seller_price, proposal_number):
        """React to the seller's n-th price proposal.

        Returns ('accept', seller_price), ('reject', None) or ('offer', new_bid).
        """
        next_bid = min(self.reservation, self.bid + self.step)
        if seller_price <= next_bid:
            # The seller asks no more than we were about to offer: take the deal.
            # (Never counteroffer at or above the seller's own ask.)
            return 'accept', seller_price
        if seller_price > self.walk_away * self.reservation:
            return 'reject', None  # far too expensive
        if proposal_number >= self.patience:
            return 'reject', None  # out of patience
        self.bid = next_bid
        return 'offer', self.bid


def make_buyer(style, reservation=None):
    if style not in BUYER_STYLES:
        raise ValueError(f'Unknown buyer: {style}')
    params = dict(BUYER_STYLES[style])
    if reservation is not None:
        params['reservation'] = reservation
    return Buyer(style, **params)
