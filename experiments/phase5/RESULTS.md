# Phase 5 results: controlled experiments

Every number below comes from the runs in `config.json`. Raw per-episode results are in `raw/`, the tables in `aggregated/`, and the figures in `charts/`. All of it is rebuilt with `python experiments/phase5/analyze.py`. **O** marks an observed result; **H** marks a hypothesis that these runs did not test.

## Setup

- **Simulator:** Phase 4 rule-based buyers (cooperative, stingy, price-sensitive). Not human buyers and not the paper's evaluators.
- **Language model:** the existing fine-tuned GPT-2 small, trained on 200 dialogues.
- **Critics:** the existing `checkpoints/q_*.pt`, trained on 200 transitions for 2 epochs. The penalty experiment retrains CHAI-prop.
- **Scenarios:** identical for every policy. Each one is a buyer type, a test item (title, description, list price) and a seed. The base seed is 42.
- **Reward:** 10 × sale price / list price for a deal, −20 for any failed deal (paper Sec. 3.1).
- **Errors:** 0 errored episodes across all runs, and 0 GPT-2 fallback turns.

## 1. Main comparison (90 episodes per policy, 30 per buyer, 5 replies × 5 prices)

| policy | deal success (95% CI) | revenue | price per deal | reward ± s.e. | turns |
|---|---|---|---|---|---|
| Rule-based | 66.7% (56–76) | 0.543 | 0.815 | −1.23 ± 1.41 | 2.33 |
| GPT-2 | 98.9% (94–100) | 0.691 | 0.698 | +6.68 ± 0.32 | 2.26 |
| CHAI-prop | 98.9% (94–100) | 0.683 | 0.690 | +6.60 ± 0.32 | 2.28 |
| CHAI-CQL | 98.9% (94–100) | 0.680 | 0.688 | +6.58 ± 0.32 | 2.28 |
| CHAI-BRAC | 96.7% (91–99) | 0.646 | 0.668 | +5.79 ± 0.53 | 2.44 |

**Paired difference in reward vs GPT-2** (same scenario, same seed; `aggregated/paired_vs_gpt2.csv`):

| policy | difference | 95% CI |
|---|---|---|
| CHAI-prop | −0.08 | −0.94 to +0.78 |
| CHAI-CQL | −0.11 | −0.96 to +0.75 |
| CHAI-BRAC | −0.89 | −2.13 to +0.35 |
| Rule-based | −7.92 | −10.63 to −5.21 |

- **Does RL improve on GPT-2? No.** O: no CHAI method beats the GPT-2 baseline. The paired intervals for prop, CQL and BRAC all include 0, so they are statistically tied with GPT-2 on these 90 episodes. Only the rule seller is clearly worse.
- **Why GPT-2 based policies beat the rule seller.** O: the rule seller never goes below 0.78 of list, which is above the stingy buyer's budget (0.74), so it loses all 30 stingy episodes. It earns the best price per deal (0.815) on the deals it does make.
- **Why the RL methods do not differ from GPT-2.**
  - O (Phase 3): the existing critics are nearly flat, with Q differences of about 0.02–0.06 between candidates. A softmax over flat Q-values is close to a uniform choice, which is exactly what the GPT-2 baseline does.
  - O: prop and CQL produced word-for-word identical negotiations in 88 of 90 paired episodes. They get the same candidates and draw from almost the same probabilities.
  - O: the policies agree in outcome with the GPT-2 baseline in only 29–34 of 90 episodes. The baseline's random picks therefore differ from the critics' softmax draws episode by episode, but not in average result.
- **Do the three RL methods behave differently?**
  - O: prop and CQL are effectively the same policy here.
  - O: BRAC differs in the prices it proposes (its actor, not the uniform 70–100% rule), sells at a lower price per deal (0.668), and has the only buyer walk-away. Its reward gap to GPT-2 is not statistically significant.
- **Where revenue comes from.** O: 53–56 of 90 episodes per GPT-2 based policy end with the seller accepting the buyer's standing bid. In the other deals the buyer accepts a seller ask drawn from 70–100% of its own bid, which is below what the buyer already offered (Phase 4 finding). This caps revenue for all four GPT-2 based policies.

## 2. Buyer behaviour (30 episodes per cell; revenue, failed deal = 0)

| policy | cooperative | stingy | price-sensitive |
|---|---|---|---|
| Rule-based | **0.850** | 0.000 (0/30 deals) | **0.780** |
| GPT-2 | 0.812 | **0.589** | 0.671 |
| CHAI-prop | 0.787 | 0.574 | 0.687 |
| CHAI-CQL | 0.779 | 0.574 | 0.687 |
| CHAI-BRAC | 0.737 | 0.584 | 0.617 |

- **Cooperative and price-sensitive buyers:** O: the rule seller is best. It accepts the cooperative buyer's 0.85 opening bid at once, and its 0.78 ask is within the price-sensitive buyer's reach.
- **Stingy buyers:** O: GPT-2 is best (0.589). Every GPT-2 based policy closes 100% of stingy deals, but at 0.57–0.59, below the buyer's own 0.62 opening bid.
- **Among the CHAI methods:** O: the differences are small. Against the price-sensitive buyer, BRAC is lowest (0.617).

## 3. Candidate count (30 episodes per point, 10 per buyer; 5×5 reuses those scenarios from the main run)

| setting | policy | distinct actions per turn | GPT-2 duplicate rate | success | revenue | reward ± s.e. | turns |
|---|---|---|---|---|---|---|---|
| 3×3 | GPT-2 | 2.38 | 0.56 | 100% | 0.724 | +7.24 ± 0.21 | 2.13 |
| 3×3 | CHAI-prop | 2.48 | 0.54 | 90% | 0.656 | +4.56 ± 1.53 | 2.30 |
| 3×3 | CHAI-CQL | 2.48 | 0.54 | 90% | 0.656 | +4.56 ± 1.53 | 2.30 |
| 3×3 | CHAI-BRAC | 2.31 | 0.59 | 97% | 0.700 | +6.33 ± 0.93 | 2.33 |
| 5×5 | GPT-2 | 4.10 | 0.64* | 100% | 0.691 | +6.91 ± 0.24 | 2.27 |
| 5×5 | CHAI-prop | 4.40 | 0.64* | 97% | 0.676 | +6.10 ± 0.92 | 2.50 |
| 5×5 | CHAI-CQL | 4.40 | 0.64* | 97% | 0.668 | +6.01 ± 0.92 | 2.50 |
| 5×5 | CHAI-BRAC | 4.48 | 0.63* | 97% | 0.638 | +5.72 ± 0.94 | 2.73 |
| 7×7 | GPT-2 | 6.68 | 0.66 | 100% | 0.671 | +6.71 ± 0.22 | 2.30 |
| 7×7 | CHAI-prop | 6.14 | 0.67 | 100% | 0.705 | +7.05 ± 0.24 | 2.20 |
| 7×7 | CHAI-CQL | 6.19 | 0.67 | 100% | 0.699 | +6.99 ± 0.23 | 2.23 |
| 7×7 | CHAI-BRAC | 5.90 | 0.66 | 90% | 0.640 | +4.40 ± 1.52 | 2.77 |

\* The 5×5 duplicate rates come from all 90 main-run episodes (same settings).

- **Diversity scales with candidates.** O: more candidates means more distinct actions per turn (about 2.4 → 4.3 → 6.2).
- **Most GPT-2 samples are duplicates.** O: 54–67% of all samples are repeats, and the rate rises with the candidate count.
- **The CHAI rewards have no consistent trend.** O: each low CHAI reward comes from 1–3 failed deals at −20 out of 30 (prop and CQL at 3×3, BRAC at 7×7), and the standard errors (about 1.5) cover the differences.
- **GPT-2 baseline revenue falls slightly as candidates increase** (0.724 → 0.691 → 0.671). O: with more prices per priced reply, uniform choice picks price proposals more often. The buyer-accepted share goes 5/30 → 11/30 → 23/30, and those asks are below the buyer's bid.
- **No evidence that diversity helps.** O: more candidate diversity does not improve the CHAI policies. H: this is expected while the critics are nearly flat; it would need retesting with better-trained critics.

## 4. Failed-deal penalty (CHAI-prop retrained on 937 transitions, 3 epochs; 90 episodes each)

Only the reward of rejected deals in the training data was changed. The data, the cached GPT-2 proposals (0 cache misses), the encoder and the seed were identical. The −20 retrain is bit-identical to the Phase 3 critic.

| training penalty | success | revenue | turns | reward (−20 scale) | reward (own penalty) |
|---|---|---|---|---|---|
| −5 | 98.9% | 0.676 | 2.23 | +6.53 | +6.70 |
| −20 | 98.9% | 0.675 | 2.22 | +6.52 | +6.52 |
| −50 | 98.9% | 0.677 | 2.22 | +6.55 | +6.21 |

- **The penalty did not change the negotiation strategy.** O: success, revenue and length are the same within 0.003. Each run had the same single failure (a seller reject against the price-sensitive buyer).
- **Why.** O: Q(reject) after a buyer offer is +7.6 to +8.1 for all three critics (40 validation states), where the intended values are −5, −20 and −50. The critics did not learn the rejection outcome. H: only about 8 of the 937 training transitions are rejections, which is too few to learn from. A full-data retrain would test this.
- **Compared with the historical prop critic:** O: this retrained −20 critic, with the Phase 3 corrections and more data, scores similarly to the historical one in the simulator (reward +6.52 vs +6.60).

## 5. Additional contribution: potentially deceptive statements

Defined narrowly in `evaluation/deception.py`. Ordinary counteroffers are never counted.
- **Broken finality claim:** the seller says its price is firm, final or lowest, then later in the same episode offers or sells lower.
- **Misstated listing price:** the seller says the item is "listed at [PRICE]" with the wrong price.

O, over the 450 main-run episodes:
- **Listing claims:** none occurred.
- **Finality claims:** the detector flagged 7 statements (GPT-2 1, prop 2, CQL 2, BRAC 2), 6 of them marked broken.
- **Manual review** (`aggregated/deception_review.csv`, reviewed by the AI assistant; a team member should re-check): only **2 of 7** are genuine finality claims, and both are garbled. The other 5 are role confusion, a reference to the buyer's request, or a future intention.

**Conclusion:** with at most 2 genuine cases in 90 episodes per policy, these runs cannot support any claim that one policy is more deceptive than another. Measuring this properly needs more fluent generation and many more episodes.

## Limitations and reproducibility

- **Sample size:** 90 episodes per policy is better than 5, but the success intervals are still about ±5 points. Rewards are dominated by rare −20 failures, so small differences are not meaningful.
- **Simulator:** the buyers are scripted. The seller's price proposals come from 70–100% of the buyer's bid (paper rule applied to the simulator state), which caps revenue below the buyer's own offers. Response quality is not measured, since no human ratings were collected.
- **Critics:** the existing critics are under-trained (200 transitions). The penalty experiment covers CHAI-prop only, because of CPU limits.
- **Reproducibility:** same seed + code + checkpoints → identical results on the same machine (tested). The 5×5 rows here exactly reproduce the separate Phase 4 run (prop: 96.7%, 0.676, +6.10). Different hardware may change GPT-2 sampling.
