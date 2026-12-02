"""Command-line entry point for the whole project.

Run 'python main.py --help' to list the commands: prepare, train-lm, train-q,
demo, evaluate and smoke. Each command is a thin wrapper around one module.
"""
import argparse
from pathlib import Path
import config
from config import (DATA, RAW_DATA, FIXTURE_RAW, FIXTURE_DATA, CHECKPOINTS, RESULTS,
                    LM_NAME, LM_EPOCHS, LM_BATCH, N_REPLIES, N_PRICES, SEED, EVAL_EPISODES,
                    seed_everything)
from data.preprocess import prepare, download_raw, read_jsonl
from data.fixture import make_fixture
from models.generator import GPT2Generator, TemplateGenerator
from training.train_generator import train_generator
from training.train_q import train_q, QAgent
from simulation.buyers import BUYER_STYLES
from simulation.environment import RuleSeller, LMSeller, simulate, DEFAULT_DESCRIPTION
from evaluation.evaluate import evaluate


def print_dataset_example(d, turns=6):
    """Show the real CraigslistBargain dialogue the demo negotiates over."""
    print('=== 1. Real CraigslistBargain example (test split, prices masked as [PRICE]) ===')
    print(f"Item: {d['title']} | category: {d.get('category', '')} | list price: ${d['list_price']:.2f}")
    print(f"Description: {d.get('description', '')[:160]}")
    for event in d['events'][:turns]:
        price = f"  (price = {event['price']:.2f} x list)" if event.get('price') is not None else ''
        print(f"  {event['role']:>6} [{event['kind']}]: {event['text'][:90]}{price}")
    if len(d['events']) > turns:
        print(f'  ... {len(d["events"]) - turns} more events in the original dialogue')


def print_buyer(style):
    """Show the settings of the simulated buyer used in the demo."""
    p = BUYER_STYLES[style]
    print(f'\n=== 2. Simulated buyer: {style} ===')
    print(f"Opens at {p['first_bid']:.2f} x list, budget {p['reservation']:.2f}, raises {p['step']:.3f} per round, "
          f"walks away above {p['walk_away'] * p['reservation']:.2f}, patience {p['patience']} proposals")


def get_generator(args):
    """Fine-tuned GPT-2 by default; the untrained template generator only for quick tests."""
    return TemplateGenerator() if args.backend == 'template' else GPT2Generator(args.generator)


def make_seller(name, generator, checkpoint_dir):
    """Build one seller policy by name: rule-based, plain GPT-2, or a CHAI critic (prop/cql/brac)."""
    if name == 'rule':
        return RuleSeller()
    if name == 'lm':
        return LMSeller(generator)
    return QAgent(checkpoint_dir/f'q_{name}.pt', generator)


def existing_outputs(paths):
    """Return the paths that already hold results: a file, or a folder that is not empty."""
    return [p for p in map(Path, paths) if p.is_file() or (p.is_dir() and any(p.iterdir()))]


def main():
    parser = argparse.ArgumentParser(description='CHAI offline-RL research prototype')
    subs = parser.add_subparsers(dest='cmd', required=True)
    prep = subs.add_parser('prepare', help='Create normalized data and seller RL transitions')
    prep.add_argument('--download', action='store_true', help='Download official CraigslistBargain source')
    prep.add_argument('--raw-dir', type=Path, default=RAW_DATA)
    prep.add_argument('--fixture', action='store_true', help='Synthetic toy data ONLY for smoke tests')
    prep.add_argument('--limit', type=int, default=0)
    prep.add_argument('--output', type=Path, default=DATA)
    prep.add_argument('--overwrite', action='store_true', help='Allow replacing existing data files')
    lm = subs.add_parser('train-lm', help='Fine-tune GPT-2 on seller response text')
    lm.add_argument('--model', default=LM_NAME)
    lm.add_argument('--epochs', type=int, default=LM_EPOCHS)
    lm.add_argument('--batch-size', type=int, default=LM_BATCH)
    lm.add_argument('--max-train', type=int, default=0)
    lm.add_argument('--data-dir', type=Path, default=DATA)
    lm.add_argument('--output', type=Path, default=CHECKPOINTS/'generator',
                    help='Where to save the fine-tuned model (default %(default)s)')
    lm.add_argument('--overwrite', action='store_true', help='Allow replacing an existing model folder')
    # train-q, demo and evaluate share the candidate-generation options.
    for name in ('train-q', 'demo', 'evaluate'):
        sub = subs.add_parser(name)
        sub.add_argument('--backend', choices=['gpt2', 'template'], default='gpt2')
        sub.add_argument('--data-dir', type=Path, default=DATA)
        sub.add_argument('--generator', type=Path, default=CHECKPOINTS/'generator')
        sub.add_argument('--n-replies', type=int, default=N_REPLIES)
        sub.add_argument('--n-prices', type=int, default=N_PRICES)
        sub.add_argument('--price-range', choices=['paper', 'wide'], default=config.PRICE_RANGE,
                         help="Candidate prices: 'paper' = 70-100%% of previous price; "
                              "'wide' = between buyer's offer and seller's previous ask (default %(default)s)")
        if name in ('train-q', 'evaluate'):
            sub.add_argument('--overwrite', action='store_true', help='Allow replacing an existing output file')
        if name in ('demo', 'evaluate'):
            sub.add_argument('--checkpoints', type=Path, default=None, help='Folder with q_{method}.pt')
            sub.add_argument('--seed', type=int, default=SEED, help='Base random seed (default %(default)s)')
        if name == 'train-q':
            sub.add_argument('--method', choices=['prop', 'cql', 'brac'], required=True)
            sub.add_argument('--encoder', choices=['hashed', 'gpt2'], default='hashed')
            sub.add_argument('--epochs', type=int, default=3)
            sub.add_argument('--max-train', type=int, default=0)
            sub.add_argument('--failed-penalty', type=float, default=None,
                             help='Experiment: reward for rejected deals (default: config, -20)')
            sub.add_argument('--output', type=Path, default=None, help='Checkpoint path')
        elif name == 'demo':
            sub.add_argument('--policy', choices=['rule', 'lm', 'prop', 'cql', 'brac'], default='prop')
            sub.add_argument('--buyer', choices=['cooperative', 'stingy', 'sensitive'], default='cooperative')
            sub.add_argument('--item', type=int, default=0, help='Index of the test dialogue to negotiate over')
        else:
            sub.add_argument('--policies', default='rule,lm,prop,cql,brac')
            sub.add_argument('--episodes', type=int, default=EVAL_EPISODES, help='Episodes PER BUYER type')
            sub.add_argument('--label', default='real', choices=['real', 'fixture'])
            sub.add_argument('--output', type=Path, default=None,
                             help='JSON path (a .csv with one row per episode is written next to it)')
    subs.add_parser('smoke', help='Run fixture + 3 Q methods + evaluation, no GPT-2 downloads')
    args = parser.parse_args()

    def refuse_overwrite(paths):
        """Stop before any work if an output already exists, unless --overwrite was given."""
        found = existing_outputs(paths)
        if found and not args.overwrite:
            parser.error('refusing to overwrite existing output: ' + ', '.join(map(str, found)) +
                         '. Choose a new --output path, or add --overwrite to replace it.')

    seed_everything()
    if args.cmd == 'prepare':
        # Raw dialogues -> normalised dialogues + seller transitions (JSONL).
        raw = make_fixture(FIXTURE_RAW) if args.fixture else (
            download_raw(args.raw_dir) if args.download else
            {s: args.raw_dir/f'{s}.json' for s in ('train', 'validation', 'test')})
        output_dir = FIXTURE_DATA if args.fixture and args.output == DATA else args.output
        refuse_overwrite(output_dir/f'{split}_{kind}.jsonl' for split in ('train', 'validation', 'test')
                         for kind in ('dialogues', 'transitions'))
        prepare(raw, output_dir, args.limit or None)
        print('Example:', read_jsonl(output_dir/'train_transitions.jsonl')[0])
        print('SOURCE:', 'SYNTHETIC TEST FIXTURE' if args.fixture else 'ORIGINAL CRAIGSLISTBARGAIN')
    elif args.cmd == 'train-lm':
        # Fine-tune GPT-2 on seller replies.
        refuse_overwrite([args.output])
        train_generator(name=args.model, epochs=args.epochs, output=args.output,
                        train_file=args.data_dir/'train_transitions.jsonl',
                        val_file=args.data_dir/'validation_transitions.jsonl',
                        batch_size=args.batch_size, max_train=args.max_train)
    elif args.cmd == 'train-q':
        # Train one critic (prop, cql or brac) on the logged transitions.
        q_save = args.output or (CHECKPOINTS/'fixture' if args.backend == 'template' else CHECKPOINTS)/f'q_{args.method}.pt'
        refuse_overwrite([q_save])
        config.PRICE_RANGE = args.price_range
        train_q(args.method, get_generator(args), encoder=args.encoder, episodes=args.epochs,
                output=q_save, train_file=args.data_dir/'train_transitions.jsonl',
                max_train=args.max_train, n_replies=args.n_replies, n_prices=args.n_prices,
                failed_penalty=args.failed_penalty)
    elif args.cmd == 'smoke':
        # End-to-end check on a tiny synthetic dataset; needs no GPT-2 download.
        print('IMPORTANT: SYNTHETIC SMOKE TEST. NOT CRAIGSLISTBARGAIN RESULTS.')
        prepare(make_fixture(FIXTURE_RAW), FIXTURE_DATA)
        for method in ('prop', 'cql', 'brac'):
            train_q(method, TemplateGenerator(), episodes=1, max_train=12, n_replies=3, n_prices=3,
                    output=CHECKPOINTS/'fixture'/f'q_{method}.pt',
                    train_file=FIXTURE_DATA/'train_transitions.jsonl')
        dialogues = read_jsonl(FIXTURE_DATA/'test_dialogues.jsonl')
        policies = {'rule': RuleSeller(), 'lm-template': LMSeller(TemplateGenerator())}
        policies.update({m: QAgent(CHECKPOINTS/'fixture'/f'q_{m}.pt', TemplateGenerator())
                         for m in ('prop', 'cql', 'brac')})
        evaluate(policies, dialogues, episodes=2, output=RESULTS/'fixture_smoke.json')
    else:
        # demo (one narrated negotiation) or evaluate (many paired episodes).
        config.PRICE_RANGE = args.price_range
        if args.cmd == 'evaluate':  # check before loading GPT-2, so a refusal is instant
            path = args.output or RESULTS/('fixture_evaluation.json' if args.label == 'fixture' else 'evaluation.json')
            refuse_overwrite([path, path.with_suffix('.csv')])
        gen = get_generator(args)
        ckpt_dir = args.checkpoints or (CHECKPOINTS/'fixture' if args.backend == 'template' else CHECKPOINTS)
        if args.cmd == 'demo':
            seller = make_seller(args.policy, gen, ckpt_dir)
            rows = read_jsonl(args.data_dir/'test_dialogues.jsonl')
            d = rows[args.item % len(rows)]
            print_dataset_example(d)
            print_buyer(args.buyer)
            print(f'\n=== 3. Live negotiation: policy={args.policy}, buyer={args.buyer}, seed={args.seed}, '
                  f'{args.n_replies} replies x {args.n_prices} prices ===')
            if args.backend == 'template':
                print('WARNING: template backend is NOT fine-tuned GPT-2.')
            seed_everything(args.seed)
            run = simulate(seller, args.buyer, title=d['title'], list_price=d['list_price'],
                           description=d.get('description') or DEFAULT_DESCRIPTION,
                           verbose=True, show_q=True,
                           n_replies=args.n_replies, n_prices=args.n_prices)
            print('\n=== 4. Result ===')
            if run['deal']:
                print(f"Deal at ${run['final_price']:.2f} = {run['normalized_price']:.1%} of the "
                      f"${d['list_price']:.2f} list price; seller reward {run['reward']:+.2f}")
            else:
                print(f"No deal ({run['outcome']}); seller reward {run['reward']:+.2f}")
            print(f"Fallback (non-GPT-2) seller turns: {run['fallback_seller_turns']} of {run['turns']}")
        else:
            selection = [p.strip() for p in args.policies.split(',') if p.strip()]
            for name in selection:
                if name not in ('rule', 'lm', 'prop', 'cql', 'brac'):
                    parser.error(f'Invalid policy: {name}')
            policies = {name: make_seller(name, gen, ckpt_dir) for name in selection}
            evaluate(policies, read_jsonl(args.data_dir/'test_dialogues.jsonl'), args.episodes, path,
                     n_replies=args.n_replies, n_prices=args.n_prices, seed=args.seed)
            print('DATA LABEL:', args.label.upper(), '(user-provided; verify source before reporting)')


if __name__ == '__main__':
    main()
