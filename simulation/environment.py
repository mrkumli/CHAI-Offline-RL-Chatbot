"""Runnable negotiation loop: seller actions, buyer counteroffers, terminal reward.

One episode:
  1. The buyer opens with a price in a chat message ("Would you take [PRICE]?").
  2. Each seller turn is one action:
       accept               -> deal at the buyer's current offer   (outcome 'seller_accepted')
       reject               -> no deal                             (outcome 'seller_rejected')
       offer, or a message  -> a price proposal; the buyer accepts, rejects or counters
         containing [PRICE]    ('buyer_accepted' / 'buyer_rejected')
       any other message    -> chat; the buyer repeats its offer as a FORMAL final offer
  3. After SIM_MAX_TURNS seller turns without a result, the episode ends ('timeout').

Why two buyer turn formats: real CraigslistBargain buyers state prices in chat messages
~71% of the time while bargaining, and make a formal 'offer' when settling (sellers then
accept 68% of the time). Formal offers on EVERY turn made GPT-2 propose only 'accept';
messages on every turn made it chat until the time limit.
"""
import random
from data.preprocess import PRICE_TOKEN
from models.generator import render
from rl.prop import candidates
from simulation.buyers import make_buyer
from config import REJECTION_REWARD, SUCCESS_MULTIPLIER, N_REPLIES, N_PRICES, SIM_MAX_TURNS

DEFAULT_DESCRIPTION = 'Used item in good condition.'
BUYER_OPENING = f'Hi! Would you take {PRICE_TOKEN} for it?'
BUYER_COUNTER = f'How about {PRICE_TOKEN}?'
OUTCOMES = ('seller_accepted', 'buyer_accepted', 'seller_rejected', 'buyer_rejected', 'timeout')


def seller_reward(deal, final_price, list_price):
    """CHAI paper Sec. 3.1: 10 x (sale price / list price) on a deal, -20 otherwise.

    Every failed episode (either side rejects, or the turn limit is reached) is a
    failed deal and receives the same -20 penalty.
    """
    return SUCCESS_MULTIPLIER * final_price / list_price if deal else REJECTION_REWARD


class RuleSeller:
    """Rule-based seller benchmark (explicitly not from the CHAI paper)."""
    def decide(self, state, **_):
        buyer_offer = next((h['price'] for h in reversed(state['history'])
                            if h['role'] == 'buyer' and h.get('price') is not None), None)
        if buyer_offer is not None and buyer_offer >= .82:
            return {'kind': 'accept', 'text': 'accept', 'price': buyer_offer}, []
        price = max(.78, min(.95, state['last_price'] * .96))
        return {'kind': 'offer', 'text': 'offer', 'price': price}, []


class LMSeller:
    """Plain GPT-2 baseline: same candidates as CHAI, chosen uniformly (no Q-values)."""
    def __init__(self, generator):
        self.generator = generator

    def decide(self, state, n_replies=N_REPLIES, n_prices=N_PRICES, **_):
        possibilities = candidates(state, self.generator, n_replies, n_prices)
        # Return the candidate list (no scores) so evaluation can measure diversity.
        return random.choice(possibilities), [(a, None) for a in possibilities]


def buyer_turn(text, price):
    """A buyer chat message that states a price (used to bargain)."""
    return {'role': 'buyer', 'kind': 'message', 'text': text, 'price': price}


def buyer_final_offer(price):
    """A formal buyer 'offer' event (used when the seller only chats)."""
    return {'role': 'buyer', 'kind': 'offer', 'text': 'offer', 'price': price}


def can_move_deal(action):
    """True for actions that end the episode or propose a price (not plain chat)."""
    return action['kind'] in ('accept', 'reject', 'offer') or PRICE_TOKEN in action['text']


def say(text, price, list_price):
    """Fill the [PRICE] placeholder with a dollar amount for the printed transcript."""
    return text.replace(PRICE_TOKEN, f'${price * list_price:.2f}')


def simulate(seller, style, title='Used wooden desk', list_price=100., max_turns=SIM_MAX_TURNS,
             reservation=None, verbose=False, show_q=False,
             n_replies=N_REPLIES, n_prices=N_PRICES, description=DEFAULT_DESCRIPTION):
    """Play one negotiation between a seller policy and a scripted buyer; return its outcome and logs."""
    buyer = make_buyer(style, reservation)
    history = [buyer_turn(BUYER_OPENING, buyer.bid)]
    transcript = [('buyer', say(BUYER_OPENING, buyer.bid, list_price))]
    deal, final_price, outcome = False, None, 'timeout'
    fallback_seller_turns = 0
    proposals = 0  # seller price proposals seen by the buyer (its patience counter)
    candidate_counts, distinct_replies, actionable_counts = [], [], []
    sampling_stats = []  # GPT-2 sampler stats per seller turn (requested/unique/duplicates...)
    seller_actions = []
    for turn in range(1, max_turns + 1):
        state = {'title': title, 'description': description,
                 'list_price': float(list_price), 'history': list(history),
                 'last_price': buyer.bid, 'last_type': history[-1]['kind']}
        action, scored = seller.decide(state, n_replies=n_replies, n_prices=n_prices,
                                       show=bool(verbose and show_q))  # demo: candidates every turn
        generator = getattr(seller, 'generator', None)
        stats = getattr(generator, 'last_sampling_stats', None)
        if scored and stats:
            sampling_stats.append(dict(stats))
        seller_actions.append({k: action.get(k) for k in ('kind', 'text', 'price', 'source')})
        if scored:  # GPT-2 based sellers: how many distinct options were there?
            candidate_counts.append(len(scored))
            distinct_replies.append(len({(a['kind'], a['text']) for a, _ in scored}))
            actionable_counts.append(sum(can_move_deal(a) for a, _ in scored))
        if action.get('source') == 'gpt2_fallback':
            fallback_seller_turns += 1
            if verbose:
                print('WARNING: this seller turn uses a flagged GPT-2 emergency fallback.')
        transcript.append(('seller', render(action, list_price)))
        history.append({'role': 'seller', **action})
        if action['kind'] == 'accept':
            # The buyer always has a standing offer, so accepting closes the deal at it.
            deal, final_price, outcome = True, buyer.bid * list_price, 'seller_accepted'
            break
        if action['kind'] == 'reject':
            outcome = 'seller_rejected'
            break
        if can_move_deal(action):  # an offer, or a message containing [PRICE]
            proposals += 1
            ask = float(action.get('price') or buyer.bid)
            reply, bid = buyer.reply(ask, proposals)
            if reply == 'accept':
                deal, final_price, outcome = True, ask * list_price, 'buyer_accepted'
                transcript.append(('buyer', 'Deal, I accept that offer.'))
                break
            if reply == 'reject':
                outcome = 'buyer_rejected'
                transcript.append(('buyer', 'Sorry, that is too much for me. No deal.'))
                break
            history.append(buyer_turn(BUYER_COUNTER, bid))
            transcript.append(('buyer', say(BUYER_COUNTER, bid, list_price)))
        else:  # chat without a price: the buyer puts its standing offer formally
            history.append(buyer_final_offer(buyer.bid))
            transcript.append(('buyer', say(f'My offer is {PRICE_TOKEN}. Do we have a deal?', buyer.bid, list_price)))
    reward = seller_reward(deal, final_price, list_price)
    seller_turns = sum(x[0] == 'seller' for x in transcript)
    if verbose:
        for speaker, text in transcript:
            print(f'{speaker.upper():>6}: {text}')
        print(f'Outcome={outcome}, agreement={deal}, final_price={final_price}, '
              f'reward={reward:.2f}, turns={seller_turns}')
    return {'deal': deal, 'final_price': final_price, 'reward': reward, 'outcome': outcome,
            'normalized_price': final_price / list_price if deal else None,
            'turns': seller_turns, 'transcript': transcript,
            'style': style, 'fallback_seller_turns': fallback_seller_turns,
            'candidate_counts': candidate_counts, 'distinct_replies': distinct_replies,
            'actionable_counts': actionable_counts, 'sampling_stats': sampling_stats,
            'seller_actions': seller_actions}
