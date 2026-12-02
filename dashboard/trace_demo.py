"""Record the chatbot demo: replay chosen main-run scenarios and log every seller decision.

Usage (from the project root; needs checkpoints/generator and checkpoints/q_*.pt):
    python dashboard/trace_demo.py              # refuses if dashboard/data/traces.json exists
    python dashboard/trace_demo.py --overwrite

The saved Phase 5 transcripts keep the dialogue but not the critic's Q-values, so this
script re-runs a few scenarios with the same seeds and records, for each seller turn,
every candidate GPT-2 proposed, its Q-value, its softmax probability and the choice.
Because the seeds match, each replay reproduces the saved episode exactly
(dashboard/build_data.py checks this). Reads checkpoints; writes only traces.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA, CHECKPOINTS, seed_everything  # noqa: E402
from data.preprocess import read_jsonl  # noqa: E402
from models.generator import GPT2Generator  # noqa: E402
from training.train_q import QAgent  # noqa: E402
from simulation.environment import LMSeller, simulate, DEFAULT_DESCRIPTION  # noqa: E402
from evaluation.evaluate import make_scenarios  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / 'data' / 'traces.json'
# (buyer, seed) pairs from the main run (30 episodes per buyer, base seed 42).
SCENARIOS = [('cooperative', 42), ('cooperative', 43), ('stingy', 1042), ('stingy', 1045),
             ('sensitive', 2042), ('sensitive', 2047)]


class Recorder:
    """Wraps a seller and keeps what each decide() call saw and chose."""

    def __init__(self, seller):
        self.seller = seller
        self.generator = getattr(seller, 'generator', None)  # simulate() reads its sampling stats
        self.turns = []

    def decide(self, state, **kwargs):
        action, scored = self.seller.decide(state, **kwargs)
        q_values = [q for _, q in scored]
        probs = None
        if q_values and q_values[0] is not None:  # GPT-2 baseline has no Q-values
            probs = [round(p, 5) for p in torch.softmax(torch.tensor(q_values), 0).tolist()]
        self.turns.append({
            'candidates': [{'kind': a['kind'], 'text': a['text'],
                            'price': None if a.get('price') is None else round(a['price'], 4),
                            'q': None if q is None else round(q, 5)} for a, q in scored],
            'probs': probs,
            'chosen': next((i for i, (a, _) in enumerate(scored) if a is action), None)})
        return action, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing traces.json')
    args = parser.parse_args()
    if OUTPUT.exists() and not args.overwrite:
        parser.error(f'refusing to overwrite {OUTPUT}. Add --overwrite to replace it.')

    generator = GPT2Generator(CHECKPOINTS / 'generator')
    sellers = {'lm': LMSeller(generator)}
    sellers.update({m: QAgent(CHECKPOINTS / f'q_{m}.pt', generator) for m in ('prop', 'cql', 'brac')})
    # Same scenario list as the main evaluation: 30 episodes per buyer, seed 42.
    scenarios = make_scenarios(read_jsonl(DATA / 'test_dialogues.jsonl'), 30, 42)
    traces = []
    for sc in (s for s in scenarios if (s['buyer'], s['seed']) in SCENARIOS):
        for name, seller in sellers.items():
            recorder = Recorder(seller)
            seed_everything(sc['seed'])  # identical random stream to the saved episode
            run = simulate(recorder, sc['buyer'], title=sc['title'], list_price=sc['list_price'],
                           description=sc['description'] or DEFAULT_DESCRIPTION)
            traces.append({'policy': name, 'buyer': sc['buyer'], 'seed': sc['seed'],
                           'title': sc['title'], 'list_price': sc['list_price'],
                           'outcome': run['outcome'], 'reward': run['reward'],
                           'normalized_price': run['normalized_price'],
                           'transcript': run['transcript'], 'turns': recorder.turns})
            print(f'{name:5} {sc["buyer"]:12} seed {sc["seed"]}: {run["outcome"]}, reward {run["reward"]:+.2f}')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(traces, ensure_ascii=False), encoding='utf-8')
    print('Saved', OUTPUT)


if __name__ == '__main__':
    main()
