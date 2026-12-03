# CHAI negotiation chatbot: an offline-RL seller (course project)

**Final Project** for Artificial Intelligence (Section L3), Habib University. Instructor: Prof. Ayesha Enayat.  
Team: Kumail Rizvi, Wasiq Shaikh, Moosa Owais. The final report is [`docs/CHAI_Final_Report.pdf`](docs/CHAI_Final_Report.pdf).

A student reimplementation of the ideas in **CHAI: A CHatbot AI for Task-Oriented Dialogue with Offline Reinforcement Learning** ([Verma et al., NAACL 2022](https://aclanthology.org/2022.naacl-main.332/)), trained on the [CraigslistBargain](https://huggingface.co/datasets/stanfordnlp/craigslist_bargains) dataset.

The chatbot plays the **seller** in a second-hand price negotiation. At every turn it:

1. asks a fine-tuned **GPT-2** for several possible replies (with prices hidden as `[PRICE]`);
2. pairs those replies with several **candidate prices**;
3. scores every (reply, price) pair with a **Q-network** trained offline with **CHAI-prop**, **CQL** or **BRAC**;
4. picks one, with higher-scoring pairs more likely.

A simple **simulator** with three rule-based buyers (cooperative, stingy, price-sensitive) is used to compare five sellers: rule-based, plain GPT-2, CHAI-prop, CHAI-CQL and CHAI-BRAC.

> **Project status (honest summary).** The full pipeline runs end to end and is tested. It is **not** a reproduction of the paper's results. We use GPT-2 *small*, 200 training dialogues, rule-based buyers instead of the paper's evaluation, and no human ratings. In our experiments the three offline-RL methods did **not** beat the plain GPT-2 baseline; see [Results](#results). No code from the CHAI authors is used.

---

## Architecture

```
CraigslistBargain JSON (data/raw)
        │  python main.py prepare
        ▼
data/processed/*_dialogues.jsonl, *_transitions.jsonl
   prices masked as [PRICE]; one transition per seller turn:
   (state = item + dialogue so far, action = seller turn, reward, next state, done)
        │                                   │
        │ python main.py train-lm           │ python main.py train-q --method prop|cql|brac
        ▼                                   ▼
checkpoints/generator  (GPT-2)  ──────►  checkpoints/q_prop.pt, q_cql.pt, q_brac.pt
        │  candidate replies                 │  Q(state, action) scores
        └──────────────┬─────────────────────┘
                       ▼
       seller turn: replies x prices  →  Q-values  →  softmax choice
                       │
                       ▼  python main.py demo / evaluate
       simulation/: buyer reacts (accept / reject / counteroffer)  →  reward
```

**How a state and action become numbers** (`rl/features.py`): GPT-2 reads the item and the last 12 turns and gives a 768-number summary (the mean of its hidden states). The state is `[summary, last price, last move type]`; the action is `[summary of state + candidate reply, candidate price, reply type]`. Together they form 1,546 numbers, the input to a small network: Linear(256) → ReLU → Linear(256) → ReLU → one Q-value.

**Reward** (paper Sec. 3.1): 10 × (sale price / list price) if a deal happens; −20 if the negotiation fails.

## Folder structure

```
config.py               all settings (paths, hyperparameters, seeds) in one place
main.py                 command-line interface (prepare, train-lm, train-q, demo, evaluate, smoke)
data/preprocess.py      raw JSON -> dialogues + seller transitions, [PRICE] masking
data/fixture.py         tiny invented dataset for offline smoke tests
models/generator.py     GPT-2 sampling (retries, duplicate removal, flagged fallback)
models/q_network.py     the Q-network
training/train_generator.py   GPT-2 fine-tuning
training/train_q.py     offline Q training for prop / CQL / BRAC, and QAgent (the CHAI seller)
rl/features.py          state/action -> numbers
rl/prop.py              candidate actions and the CHAI-prop target
rl/cql.py               CQL penalty
rl/brac.py              BRAC price policy, behaviour prior, KL objective
simulation/buyers.py    the three buyers
simulation/environment.py     negotiation loop, rule-based and GPT-2 sellers, reward
evaluation/evaluate.py  paired evaluation, metrics, JSON/CSV/transcripts
evaluation/deception.py narrowly defined "broken final-price claim" detector
experiments/phase5/     controlled experiments: config, raw results, aggregated tables, charts
experiments/price_range/  pilot comparing the paper price range with the wide range
results/                saved evaluation outputs
dashboard/              React results dashboard and chatbot replay (static page + data)
tests/                  pytest suite (runs without GPT-2 weights)
docs/                   final project report (PDF)
```

## Installation

Python 3.10+ (tested with the official CPython 3.11; MSYS2/MinGW Python cannot install PyTorch). Use a virtual environment.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only build (smaller)
python -m pip install -r requirements.txt
```

Tested versions (all results in this repo): torch 2.15.0+cpu, transformers 4.57.6, numpy 2.3.4, matplotlib 3.10.7, pytest 8.3.5.

Dependencies: `torch`, `transformers` (4.x), `numpy`, `pytest`, plus `matplotlib` only for the experiment charts. For an NVIDIA GPU, first install the matching PyTorch build from <https://pytorch.org/get-started/locally/>. Everything runs on CPU, but GPT-2 training and Q training with GPT-2 features are slow there; Google Colab with a GPU is recommended for training.

## 1. Prepare the dataset

```bash
python main.py prepare --download            # downloads the official JSON into data/raw, then processes it
python main.py prepare                       # if data/raw/{train,validation,test}.json already exist
python main.py prepare --limit 200           # development subset: the first 200 dialogues per split
```

If the download fails, put the three CraigslistBargain JSON files in `data/raw/` by hand. `prepare` keeps the official train/validation/test splits, masks prices, skips dialogues with impossible prices (> 3× list price) and prints an example transition. Our checkpoints were trained on `--limit 200`.

## 2. Train

`prepare`, `train-lm`, `train-q` and `evaluate` never replace existing data, models or results: if the output already exists they stop immediately with an error. Give a new `--output` path, or add `--overwrite` when you really mean to replace it. (`smoke` only rewrites its own synthetic fixture files.)

```bash
# GPT-2 (needs internet once to download base GPT-2); --output defaults to checkpoints/generator
python main.py train-lm --model gpt2 --epochs 1 --batch-size 2 --output checkpoints/generator_v2

# The three offline-RL critics (each saves checkpoints/q_<method>.pt unless --output is given)
python main.py train-q --method prop --encoder gpt2 --epochs 3
python main.py train-q --method cql  --encoder gpt2 --epochs 3
python main.py train-q --method brac --encoder gpt2 --epochs 3
```

Useful options: `--max-train N` (use only N transitions), `--n-replies` / `--n-prices` (candidates per turn, default 5 × 5), `--failed-penalty X` (experiment: reward for rejected deals instead of −20), `--price-range paper|wide` (also for `demo` and `evaluate`; see Limitations). Hyperparameters live in `config.py`.

## 3. Run a negotiation (demo)

```bash
python main.py demo --policy prop --buyer cooperative
python main.py demo --policy brac --buyer stingy --item 3 --seed 1
```

`--policy` is `rule`, `lm`, `prop`, `cql` or `brac`; `--buyer` is `cooperative`, `stingy` or `sensitive`. The demo prints:
1. a real CraigslistBargain dialogue from the test split (prices masked);
2. the simulated buyer's settings;
3. for the first seller turn of a CHAI policy, every candidate reply with its price and Q-value, and the selected one;
4. the full negotiation, the outcome, the final price, the reward and the number of fallback (non-GPT-2) turns.

## 4. Evaluate all five policies

```bash
python main.py evaluate --episodes 30 --seed 42 --output results/my_eval.json
```

All five policies play the same buyer/item/seed scenarios (`--episodes` is per buyer type). It writes:
- `my_eval.json`: success rate with a 95% interval, revenue, reward ± standard error, turns, outcome counts, fallback rate, candidate diversity, per-buyer results;
- `my_eval.csv`: one row per episode;
- `my_eval.transcripts.jsonl`: full dialogues.

Failed or crashed episodes are recorded, never skipped. Fewer than 30 episodes per buyer gives wide intervals.

## 5. Offline checks (no GPT-2 needed)

```bash
python -m pytest -q          # 114 tests; the one test that needs checkpoints/generator is skipped if absent
python main.py smoke         # synthetic fixture -> 3 critics -> 5-policy evaluation (NOT real results)
python main.py demo --backend template --data-dir data/fixture_processed --policy brac --buyer stingy
```

`smoke` writes only to `data/fixture_processed`, `checkpoints/fixture/` and `results/fixture_smoke.json`.

## 6. Results dashboard

`dashboard/` is a single-page React app (React loads from a CDN, so no npm install is needed, but it needs internet access). It has four tabs:
- **Results:** the main comparison, paired differences against GPT-2 and revenue by buyer type;
- **Chatbot demo:** step-by-step example negotiations (two per buyer type, four sellers each), showing each turn's 25 candidates (5 replies x 5 prices), their Q-values and choice probabilities;
- **Episodes:** all 450 main-run episodes, with the five sellers side by side on the same scenario;
- **Experiments:** candidate count, failed-deal penalty, price-range pilot and deception check.

Live version: **https://mrkumli.github.io/CHAI-Offline-RL-Chatbot/** (published from `main` by `.github/workflows/pages.yml` whenever `dashboard/` changes). To run it locally instead:

```bash
python -m http.server 8765 --directory dashboard     # then open http://localhost:8765
```

It must be served over HTTP; opening `index.html` directly cannot load its data. The data in `dashboard/data/` is built by:

```bash
python dashboard/build_data.py               # summary.json + episodes.json from experiments/phase5 and experiments/price_range
python dashboard/demo_conversations.py --overwrite   # demo.json: the chatbot demo's example negotiations (no checkpoints needed)
python dashboard/trace_demo.py --overwrite   # traces.json: replays of six main-run scenarios with the trained checkpoints (a few minutes)
```

`demo_conversations.py` uses the project's own code for the candidate prices and duplicate removal (`rl/prop.py`, wide price range), the scripted buyers and the reward (`simulation/`); the seller reply texts and the critics' Q-values are example values, so the demo shows how a turn works rather than the trained checkpoints' output. `trace_demo.py` records what the trained checkpoints actually did on six main-run scenarios (every candidate, Q-value and choice); `build_data.py` checks that each of those replays matches its saved episode exactly.

## Checkpoint and result locations

| path | what | in git? |
|---|---|---|
| `checkpoints/generator/` | fine-tuned GPT-2 small (+ tokenizer with `[PRICE]`) | no (498 MB) |
| `checkpoints/q_prop.pt`, `q_cql.pt`, `q_brac.pt` | the critics used in the experiments (200 transitions, 2 epochs) | no |
| `checkpoints/fixture/` | smoke-test critics (synthetic data) | no |
| `experiments/phase5/checkpoints/penalty_m*/q_prop.pt` | CHAI-prop retrained with penalty −5 / −20 / −50 | no |
| `data/raw/`, `data/processed/` | dataset files | no |
| `results/`, `experiments/phase5/` | evaluation outputs, tables, charts | yes |

Record checkpoint SHA256 hashes when sharing results, because the weights are not in git.

## Results

From `experiments/phase5/aggregated/`: 90 episodes per policy, same scenarios, seed 42.

| policy | deal success | revenue | reward ± s.e. |
|---|---|---|---|
| Rule-based | 66.7% | 0.543 | −1.23 ± 1.41 |
| GPT-2 | 98.9% | 0.691 | +6.68 ± 0.32 |
| CHAI-prop | 98.9% | 0.683 | +6.60 ± 0.32 |
| CHAI-CQL | 98.9% | 0.680 | +6.58 ± 0.32 |
| CHAI-BRAC | 96.7% | 0.646 | +5.79 ± 0.53 |

The CHAI methods are statistically tied with GPT-2: paired reward differences are −0.08 [−0.94, +0.78] for CHAI-prop, −0.11 [−0.96, +0.75] for CHAI-CQL and −0.89 [−2.13, +0.35] for CHAI-BRAC, while the rule-based seller is clearly worse (−7.92 [−10.63, −5.21]). The critics give almost identical Q-values to all candidates, so the softmax choice is close to uniform, like the GPT-2 baseline. Only 23 of the 937 training transitions carry the −20 failure reward, which helps explain why.

Other experiments (details in the report):

- **Candidates per turn** (3×3, 5×5, 7×7): more distinct actions, but 54–67% of GPT-2 samples are duplicates and reward shows no consistent trend.
- **Failure penalty** (−5, −20, −50 in training): no measurable effect; 98.9% success in all three runs.
- **Price range** (`experiments/price_range/`, 5 episodes per buyer, a pilot only): `wide` raised the price per deal from about 0.70 to 0.76 for both GPT-2 and CHAI-prop, but each lost one deal to a stingy-buyer timeout (14/15 deals), so reward fell.
- **Deception check**: 450 episodes, 7 flagged "final price" claims, only 2 genuine on inspection; too rare to compare policies.

## Differences from the paper

| | CHAI paper | this project |
|---|---|---|
| language model | GPT-2 medium | GPT-2 small, 200 training dialogues |
| Q input, network, softmax choice, reward | as described in Sec. 4 / A.1–A.2 | same design |
| embedding scaling | not specified | per-dimension standardization (our addition) |
| proposals | resampled during training | generated once per transition |
| CQL α, γ, batch size | not reported | α = 1, γ = 0.99, batch 1 (our choices) |
| BRAC | utterance types sampled uniformly | GPT-2 candidate types; actor scored on an "offer" action |
| evaluation | the paper's own evaluation | 3 hand-written buyers; no human ratings |

## Limitations

- Small data and model: critics trained on 200–937 transitions are nearly flat; results would need a full-data GPU retrain.
- By default, candidate prices are 70–100% of the buyer's current bid (paper rule applied to our simulator), so the sellers never ask above the buyer's offer; this caps revenue. `--price-range wide` instead samples between the buyer's offer and the seller's own previous ask (list price on the first turn). The existing critics were trained with the default range, so the pilot above used them unchanged.
- Buyers are scripted; response quality (fluency, honesty) is not measured by humans.
- GPT-2 often writes bare numbers instead of `[PRICE]`, and many samples are duplicates (54–67%).
- Results are reproducible on the same machine with the same seed and checkpoints; other hardware may sample differently.

## Team

Kumail Rizvi (integration, simulator, evaluation, analysis), Wasiq Shaikh (dataset and GPT-2), Moosa Owais (Q-network and offline RL). The final report is `docs/CHAI_Final_Report.pdf`.

Development history: Phases 1–4 are on the branches `phase1-cleanup`, `phase2-data-gpt2`, `phase3-q-rl` and `phase4-sim-eval`; Phases 5–6 are on `phase5-experiments`.
