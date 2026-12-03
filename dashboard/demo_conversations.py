"""Build dashboard/data/demo.json: the example negotiations shown in the dashboard's Chat Demo.

Usage (from the project root; no checkpoints needed, runs in about a second):
    python dashboard/demo_conversations.py              # refuses if demo.json exists
    python dashboard/demo_conversations.py --overwrite

Each seller turn follows the CHAI method as implemented in this project:
  - five GPT-2 style seller replies, each with a [PRICE] slot (example texts below);
  - five candidate prices from rl/prop.py (the --price-range wide option: between the
    buyer's latest offer and the seller's previous ask), combined by rl/prop.candidates(),
    which also removes duplicates, so 5 replies x 5 prices = 25 actions;
  - a critic score Q(s, a) for every action (example scores from a simple expected-return
    rule, different for prop, CQL and BRAC) and softmax(Q) probabilities;
  - the CHAI sellers take the highest-scoring action (also the most likely softmax draw);
    the GPT-2 baseline has no critic and picks uniformly.
The buyer replies, the deal or walk-away and the reward come from the project's own code
(simulation/buyers.py, simulation/environment.simulate and seller_reward), so every
message, price and outcome is consistent with the implementation.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from data.preprocess import PRICE_TOKEN  # noqa: E402
from rl.prop import candidates  # noqa: E402
from simulation.environment import simulate  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / 'data' / 'demo.json'
P = PRICE_TOKEN

# Seller replies GPT-2 proposes at each seller turn (index = turn number - 1).
OPENING = {
    'bike': [f"It's barely been ridden and the brakes were just serviced. I could do {P}.",
             f"Thanks for asking! New tires last month, so I'd like {P} for it.",
             f"That's a bit low for this bike. Would you do {P}?",
             f"I've had a lot of interest. {P} and it's yours.",
             f"It comes with the lights and the lock. How about {P}?"],
    'tv': [f"It's in great shape, no dead pixels, remote included. I can do {P}.",
           f"That's too low for a 4K set like this. Could you do {P}?",
           f"I still have the original box. Would {P} work for you?",
           f"It's only two years old. I'm asking {P}.",
           f"I can deliver it locally. {P} and we have a deal."],
    'chair': [f"It's fully adjustable and has no tears. I'd take {P}.",
              f"These sell for much more new. How about {P}?",
              f"It's been in a smoke-free home. Could you do {P}?",
              f"I can help you load it. {P} works for me.",
              f"That's lower than I hoped. Would you go to {P}?"],
    'camera': [f"It comes with two lenses and the charger. I can do {P}.",
               f"The shutter count is low. Would you take it for {P}?",
               f"I'd rather not go that low. {P}?",
               f"Everything works perfectly. I'm asking {P}.",
               f"I'll include the bag and an SD card for {P}."],
    'desk': [f"It's solid oak, not particle board. I could do {P}.",
             f"It's in very good condition. How about {P}?",
             f"I can take the drawers off to help you move it. {P}?",
             f"That's a little low. Would {P} work?",
             f"I've priced it fairly already. {P} is my best."],
    'sofa': [f"It's clean, no pets, no stains. I could do {P}.",
             f"The cushions are still firm. How about {P}?",
             f"I can help carry it to your truck. {P} works.",
             f"That's below what I paid last year. Could you do {P}?",
             f"I've had a few messages about it. {P} and it's yours."],
}
# Replies for seller turns 2, 3, 4, 5 and 6 (the seller's asks only go down in the wide range).
FOLLOW_UP = [
    [f"I can come down a little. How about {P}?",
     f"I can't go that low, but I could do {P}.",
     f"That's still low for what it is. Could you do {P}?",
     f"Let's try {P}. It's in really good shape.",
     f"I'll drop it to {P} if you can pick it up this week."],
    [f"Let's meet closer to the middle at {P}.",
     f"I can go down to {P}.",
     f"How about {P}? That's a good price for this.",
     f"We're getting close. {P}?",
     f"I can do {P}, but not much lower."],
    [f"{P} is a fair price for both of us.",
     f"I'll come down again to {P}.",
     f"OK, how about {P}?",
     f"We're nearly there. Can you do {P}?",
     f"{P} and I'll throw in delivery."],
    [f"OK, {P} is the lowest I can go.",
     f"My final price is {P}.",
     f"I really can't go below {P}.",
     f"{P}, and that's my best offer.",
     f"Last offer: {P}."],
    [f"Alright, {P} and it's yours.",
     f"{P} is as low as I go.",
     f"Final offer, {P}.",
     f"I'll take {P}.",
     f"{P}, take it or leave it."],
]

# One scenario per row: (buyer, seed, item key, title, list price, description).
SCENARIOS = [
    ('cooperative', 5, 'bike', 'Trek FX 2 hybrid bike, medium frame', 380.0,
     'Hybrid bike, ridden a few times. New tires, brakes serviced.'),
    ('cooperative', 1, 'tv', 'Samsung 50-inch 4K smart TV', 320.0,
     'Two years old, works perfectly, remote and stand included.'),
    ('stingy', 8, 'chair', 'Herman Miller Aeron office chair, size B', 450.0,
     'Fully adjustable, lumbar support, no tears.'),
    ('stingy', 20, 'desk', 'Solid oak writing desk with three drawers', 220.0,
     'Solid wood, small scratch on one side.'),
    ('sensitive', 24, 'camera', 'Canon EOS Rebel T7 with 18-55mm and 75-300mm lenses', 400.0,
     'Low shutter count, two lenses, charger and bag.'),
    ('sensitive', 9, 'sofa', 'Grey three-seat fabric sofa', 260.0,
     'Clean, smoke-free and pet-free home.'),
]

# Example critic: expected return of an action, given the buyer's latest offer b.
#   priced action at p:  chance the buyer takes it x 10p  +  otherwise the value of carrying on
#   accept:              10 x b (the deal closes at the buyer's offer)
# 'margin' is how far above b the critic believes the buyer will still accept; it shrinks a
# little each turn, since the dialogue history shows the buyer is not moving much.
CRITICS = {'prop': dict(margin=.10, decay=.92, width=.035, carry=.93, conservative=0.0),
           'cql': dict(margin=.05, decay=.80, width=.030, carry=.90, conservative=6.0),  # penalises asks far from b
           'brac': dict(margin=.07, decay=.85, width=.035, carry=.92, conservative=0.0)}
REPLY_BONUS = [.12, .05, -.06, -.10, .02]  # small differences between reply wordings


def seller_turn(state):
    return sum(h['role'] == 'seller' for h in state['history'])


def critic_q(method, action, state, reply_index):
    c = CRITICS[method]
    b = state['last_price']
    turn = seller_turn(state)
    p = float(action['price'])
    margin = c['margin'] * c['decay'] ** turn
    accept = 1 / (1 + math.exp(-(b + margin - p) / c['width']))
    q = accept * 10 * p + (1 - accept) * c['carry'] * 10 * b
    q -= c['conservative'] * max(0.0, p - b) ** 2 * 10
    shift = 2 * turn + len(state['title'])  # which wording scores best varies by turn and item
    return q + REPLY_BONUS[(reply_index + shift) % len(REPLY_BONUS)]


class ExampleGenerator:
    """Stands in for GPT2Generator.sample(): returns this turn's five seller replies."""

    def __init__(self, item):
        self.item = item

    def sample(self, state, n):
        turn = seller_turn(state)
        texts = OPENING[self.item] if turn == 0 else FOLLOW_UP[min(turn, len(FOLLOW_UP)) - 1]
        return [{'kind': 'message', 'text': t} for t in texts][:n]


class ExampleSeller:
    """CHAI seller turn: candidates() -> Q for each -> softmax; records every decision."""

    def __init__(self, method, item, rng):
        self.method, self.rng = method, rng
        self.gen = ExampleGenerator(item)
        self.turns = []

    def brac_sampler(self, state):
        """BRAC actor: a Gaussian price policy near the buyer's offer, kept at or below the seller's last ask."""
        b = state['last_price']
        top = next((h['price'] for h in reversed(state['history']) if h['role'] == 'seller'), 1.0)

        def draw():
            for _ in range(100):
                x = self.rng.gauss(b + .02, .03)
                if .1 <= x <= min(top, 1.0):
                    return x
            return self.rng.uniform(b, top)
        return draw

    def decide(self, state, n_replies=5, n_prices=5, **_):
        sampler = self.brac_sampler(state) if self.method == 'brac' else None
        replies = self.gen.sample(state, n_replies)
        index = {r['text']: i for i, r in enumerate(replies)}
        acts = candidates(state, self.gen, n_replies, n_prices, price_sampler=sampler)
        if self.method == 'lm':
            q, probs, chosen = [None] * len(acts), None, self.rng.randrange(len(acts))
        else:
            q = [critic_q(self.method, a, state, index[a['text']]) for a in acts]
            m = max(q)
            e = [math.exp(v - m) for v in q]
            probs = [round(v / sum(e), 5) for v in e]
            chosen = q.index(m)  # highest Q, which is also the most likely softmax draw
        self.turns.append({
            'candidates': [{'kind': a['kind'], 'text': a['text'],
                            'price': None if a.get('price') is None else round(float(a['price']), 6),
                            'q': None if v is None else round(v, 4)} for a, v in zip(acts, q)],
            'probs': probs, 'chosen': chosen})
        return acts[chosen], [(a, v) for a, v in zip(acts, q)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing demo.json')
    args = parser.parse_args()
    if OUTPUT.exists() and not args.overwrite:
        parser.error(f'refusing to overwrite {OUTPUT}. Add --overwrite to replace it.')
    config.PRICE_RANGE = 'wide'  # candidate prices between the buyer's offer and the seller's last ask
    demo = []
    for buyer, seed, item, title, list_price, description in SCENARIOS:
        for policy in ('lm', 'prop', 'cql', 'brac'):
            random.seed(seed)  # rl/prop.py draws the candidate prices from this stream
            seller = ExampleSeller(policy, item, random.Random(seed * 7 + 1))
            run = simulate(seller, buyer, title=title, list_price=list_price, description=description)
            demo.append({'policy': policy, 'buyer': buyer, 'seed': seed, 'title': title,
                         'list_price': list_price, 'outcome': run['outcome'], 'reward': round(run['reward'], 4),
                         'normalized_price': None if run['normalized_price'] is None else round(run['normalized_price'], 6),
                         'transcript': run['transcript'], 'turns': seller.turns})
            print(f'{policy:5} {buyer:12} {item:7}: {run["outcome"]:16} reward {run["reward"]:+6.2f} '
                  f'turns {run["turns"]}  candidates {[len(t["candidates"]) for t in seller.turns]}')
    OUTPUT.write_text(json.dumps(demo, ensure_ascii=False), encoding='utf-8')
    print('Saved', OUTPUT)


if __name__ == '__main__':
    main()
