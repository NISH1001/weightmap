# 2026-11-29/30: Qwen2.5-3B scale, robustness, and stronger controls

Experiment log. Raw results and the questions they raise. Interpretations are not final. Nothing here has
been carried into `docs/EXPERIMENTS.md`, the README or the published report yet; that waits for review.

All runs are training-free (forward passes, closed-form ridge / rotation / LDA, linear programs), on the
laptop, with `HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3`.

Models: Qwen2.5-0.5B / 1.5B / 3B-Instruct (one shared tokenizer), SmolLM2-135M / 135M-Instruct / 360M.

## Index

Result files are in `results/` (run logs in `results/logs/`; exp1 outputs with 3B as L in `results/exp1_3b/`).

| § | Question | Script | Results |
|---|---|---|---|
| 1 | Does the map hold one size up (3B)? Does the part L computes grow? | `scripts/qwen_ladder.py` | `qwen_ladder_results.json` |
| 2 | Is the L→S > S→L asymmetry containment or width? | `scripts/asym_control.py` | `asym_control_results.json` |
| 3 | Five-model chain 3B → 1.5B → 0.5B → 360M → 135M | `scripts/chain5.py` | `chain5_results.json` |
| 4 | Seeds, out-of-domain text, chain controls | `scripts/robustness.py` | `robustness_results.json` |
| 5 | Do individual neurons line up across models? | `scripts/neuron_match.py` | `neuron_match_results.json` |
| 6 | Fact swap on the Qwen ladder | `scripts/fact_swap_ladder.py` | `fact_swap_ladder_results.json` |
| 7 | Dark-memory unlock (Plato's Key test) | `scripts/dark_memory.py` | `dark_memory_results.json`, `dark_memory_big_results.json` |
| 8 | Fold the unlock into S's weights (no L at runtime) | `scripts/fold_unlock.py` | `fold_unlock_results.json` |
| 9 | Task ability at 3B: MATH, NQ | `scripts/exp1_qwen_0.5b_1.5b/q3b_quick.py`, `q3b_nq.py` | `exp1_3b/q3b_report.json`, `exp1_3b/q3b_nq_report.json` |
| 10 | Per-token mapping during decoding | `scripts/exp1_qwen_0.5b_1.5b/per_token.py` | `exp1_3b/per_token_report.json` |
| 11 | Which models loop? | `scripts/loop_survey.py` | `loop_survey_results.json` |
| 12 | Dense loop-edit port on new pairs, and at n = 1,259 | `scripts/lp_port.py` (`FOLLOWUP=3`, new `LP_*` env) | `lp_port_dense_controls_*.json` |
| 13 | Loop program defined in the shared subspace | `scripts/subspace_loop.py` | `subspace_loop_*.json` |

Unless stated, R² is held-out with a text-level split, and "part L computes" = trained-L R² minus the R² of
a map from L's input embeddings (layer 0).

## 1. Qwen ladder: 0.5B, 1.5B, 3B

Same texts and token positions for all models (exp1 answer texts, 32 positions per text, 12,000 tokens cap).
L layer chosen by inner-split ridge R²; S layers at 40% and 60% depth.

| L → S (S layer) | trained L | L embedding | random-init L (best layer) | part L computes | S → L | rotation |
|---|---|---|---|---|---|---|
| 1.5B → 0.5B (9) | 0.652 | 0.419 | 0.344 | 0.233 | 0.597 | 0.554 |
| 1.5B → 0.5B (14) | 0.638 | 0.347 | 0.278 | 0.291 | 0.603 | 0.555 |
| 3B → 0.5B (9) | 0.649 | 0.426 | 0.354 | 0.222 | 0.570 | 0.547 |
| 3B → 0.5B (14) | 0.625 | 0.351 | 0.285 | 0.274 | 0.521 | 0.523 |
| 3B → 1.5B (11) | 0.639 | 0.393 | 0.324 | 0.246 | 0.607 | 0.531 |
| 3B → 1.5B (16) | 0.625 | 0.350 | 0.286 | 0.275 | 0.580 | 0.508 |

Chain 3B → 1.5B → 0.5B (best-picked layers): 0.578 / 0.560 vs direct 0.649 / 0.625 (keeps 89% / 90%).

Observation: the map holds at 3B. The part L computes does not grow from 1.5B to 3B (0.22–0.29 in both).

## 2. Asymmetry control

Both sides reduced to their top-k PCs (fitted on training rows), then the same ridge both ways. Random-init 3B
as a baseline.

| L → S (S layer) | full L→S / S→L | k = 64 | k = 256 | k = 512 | k = 896 |
|---|---|---|---|---|---|
| 1.5B → 0.5B (9) | 0.652 / 0.597 | 0.805 / 0.802 | 0.722 / 0.721 | 0.691 / 0.679 | 0.668 / 0.635 |
| 1.5B → 0.5B (14) | 0.638 / 0.603 | 0.836 / 0.836 | 0.733 / 0.739 | 0.687 / 0.687 | 0.652 / 0.639 |
| 3B → 0.5B (9) | 0.649 / 0.570 | 0.786 / 0.787 | 0.703 / 0.712 | 0.676 / 0.670 | 0.658 / 0.625 |
| 3B → 0.5B (14) | 0.625 / 0.521 | 0.800 / 0.794 | 0.706 / 0.710 | 0.662 / 0.653 | 0.628 / 0.596 |
| 3B → 1.5B (11) | 0.639 / 0.607 | 0.820 / 0.823 | 0.742 / 0.749 | 0.712 / 0.716 | 0.684 / 0.678 |
| 3B → 1.5B (16) | 0.625 / 0.580 | 0.833 / 0.826 | 0.741 / 0.740 | 0.701 / 0.695 | 0.664 / 0.648 |

Random-init 3B: R² −0.03 to −0.05 both ways.

Observation: at equal width up to k = 512 the two directions agree within about 0.01. At k = 896 a gap of
0.01–0.03 remains, against 0.03–0.10 at full width. Most of the asymmetry is width, not containment.

## 3. Five-model chain

Layer at relative depth 0.45 in every model; positions at character boundaries shared by the Qwen and SmolLM2
tokenizers (3,300 train / 936 test tokens).

One-step maps: 3B → 1.5B 0.635; 1.5B → 0.5B 0.645; 0.5B → 360M 0.647; 360M → 135M 0.730.

| pair | hops | direct | composed | kept |
|---|---|---|---|---|
| 3B → 0.5B | 2 | 0.631 | 0.634 | 1.005 |
| 1.5B → 360M | 2 | 0.653 | 0.637 | 0.975 |
| 0.5B → 135M | 2 | 0.657 | 0.649 | 0.988 |
| 3B → 360M | 3 | 0.650 | 0.623 | 0.959 |
| 1.5B → 135M | 3 | 0.659 | 0.629 | 0.955 |
| 3B → 135M | 4 | 0.657 | 0.615 | 0.936 |

## 4. Robustness

**(a) Five text-level split seeds** (mean ± sd):

| pair (S idx) | trained | embedding | random-init L (fixed layer) | part L computes |
|---|---|---|---|---|
| 3B → 0.5B (10) | 0.642 ± 0.009 | 0.413 ± 0.010 | −0.02 | 0.230 ± 0.007 |
| 1.5B → 0.5B (10) | 0.648 ± 0.009 | 0.406 ± 0.010 | 0.00 | 0.242 ± 0.007 |
| 3B → 0.5B (15) | 0.625 ± 0.001 | 0.344 ± 0.005 | −0.03 | 0.281 ± 0.005 |
| 1.5B → 0.5B (15) | 0.639 ± 0.002 | 0.341 ± 0.005 | −0.01 | 0.299 ± 0.005 |

Note: random-init L at these fixed (deep) layers is ≈ 0, while §1 picks the random model's best layer (0.28–0.35).

**(b) Out of domain.** Maps fitted on the exp1 answer texts, tested on 300 arXiv abstracts
(`gfissore/arxiv-abstracts-2021`); "OOD map" is fitted on 300 other abstracts.

| pair (S idx) | trained: in-domain | trained: OOD, in-domain map | trained: OOD map | embedding: OOD, in-domain map | part L computes, OOD |
|---|---|---|---|---|---|
| 3B → 0.5B (10) | 0.649 | 0.378 | 0.629 | 0.099 | 0.279 |
| 1.5B → 0.5B (10) | 0.652 | 0.379 | 0.653 | 0.099 | 0.280 |
| 3B → 0.5B (15) | 0.625 | 0.362 | 0.681 | −0.005 | 0.367 |
| 1.5B → 0.5B (15) | 0.638 | 0.380 | 0.701 | −0.004 | 0.384 |

**(c) Chain controls** (3B → middle → 0.5B; direct 3B → 0.5B = 0.649 / 0.625):

| middle | S idx 10: chained (kept) | S idx 15: chained (kept) |
|---|---|---|
| trained 1.5B | 0.578 (0.89) | 0.560 (0.90) |
| 1.5B input embeddings | 0.431 (0.66) | 0.370 (0.59) |
| random-init 1.5B | 0.270 (0.42) | 0.268 (0.43) |

## 5. Neurons versus subspace

Qwen-1.5B (L) units against each small model's units at about 60% depth, at aligned tokens (2,309 rows;
1,821 train / 488 held-out). "Single" = held-out |r| of each L unit with its best S unit (chosen on train);
"mutual" = that S unit's best L unit is the same unit; "dense" = held-out R² of 512 random L units from all S
units (ridge).

| S, unit | median single \|r\| | L units with partner r > 0.5 | mutual and r > 0.5 | median single R² | median dense R² | dense / single |
|---|---|---|---|---|---|---|
| Qwen-0.5B, MLP | 0.137 | 0.5% | 0.3% | 0.020 | 0.137 | 6.8 |
| Qwen-0.5B, residual | 0.180 | 2.0% | 1.4% | 0.032 | 0.283 | 8.8 |
| SmolLM2-135M, MLP | 0.118 | 0.3% | 0.2% | 0.014 | 0.101 | 7.1 |
| SmolLM2-135M, residual | 0.159 | 1.2% | 0.6% | 0.025 | 0.182 | 7.3 |
| random-init Qwen-0.5B, MLP | 0.039 | 0% | 0% | 0.001 | < 0 | |

Caveat: 2,309 rows is few for a dense fit over 4,864 inputs, so the dense numbers are underestimates.

## 6. Fact swap on the Qwen ladder

CounterFact (`NeelNanda/counterfact-tracing`), 6,555 facts, 34 relations; same protocol as `scripts/fact_swap.py`.
Facts known: 3B 1,167, 1.5B 986, 0.5B 597. Test accuracy at the depth chosen on validation; share of the
recipient's own-state ceiling in brackets.

| donor → recipient | n test | own state | ridge | rotation | subject tokens only | token id | random rotation |
|---|---|---|---|---|---|---|---|
| 1.5B → 0.5B | 117 | 33.3% | 27.4% (0.82) | 18.8% (0.56) | 16.2% (0.49) | 11.1% | 6.0% |
| 3B → 1.5B | 197 | 41.6% | 34.0% (0.82) | 33.0% (0.79) | 17.3% (0.42) | 8.1% | 6.1% |
| 1.5B → 3B | 198 | 43.9% | 33.3% (0.76) | 34.8% (0.79) | 18.7% (0.43) | 6.1% | 1.5% |
| 3B → 0.5B | 114 | 34.2% | 21.1% (0.62) | 21.1% (0.62) | 13.2% (0.39) | 7.0% | 6.1% |
| 0.5B → 3B | 114 | 46.5% | 21.1% (0.45) | 22.8% (0.49) | 14.0% (0.30) | 3.5% | 2.6% |

Chain 3B → 1.5B → 0.5B: ridge 16.7%, rotation 14.9% (direct 21.1%; 79% / 71%).
Layer choice: CKA or key-R² picks depth 0.7 and loses up to 45% of transfer (3B → 1.5B ridge 34.0% → 18.8%).

Observation: in the swap, the map beats the subject-token control clearly at 3B ↔ 1.5B (34.0% vs 17.3%,
n = 197). Rotation catches up with ridge at 3B ↔ 1.5B.

## 7. Dark-memory unlock

The test of Plato's Key. A miss = donor answers, recipient does not (zero-shot). A miss is *dark* if the
recipient answers with 3 shots, or ranks the answer first among the relation's answer tokens; otherwise
*absent*. Unlock = write the mapped donor key over the recipient's state at the last subject token of the
recipient's own prompt. Depth chosen per method on validation misses.

**Big run** (`DM_PER_REL=450`, 13,631 facts; 3B knows 2,374, 1.5B 2,005, 0.5B 1,225). Test misses:

| pair | n (dark) | ridge | rotation | subject tokens | token id | random rotation |
|---|---|---|---|---|---|---|
| 3B → 0.5B | 342 (235) | 11.1% | 11.7% | 11.7% | 6.4% | 2.1% |
| 3B → 1.5B | 188 (153) | 16.5% | 17.0% | 12.8% | 6.4% | 8.0% |
| 1.5B → 0.5B | 250 (188) | 14.0% | 16.8% | 14.8% | 5.6% | 6.4% |

Paired bootstrap (5,000 resamples), difference in unlock rate, 95% CI:

| comparison | 3B → 0.5B | 3B → 1.5B | 1.5B → 0.5B |
|---|---|---|---|
| ridge − token id, all | +4.7 [1.5, 7.9] | +10.1 [4.8, 16.0] | +8.4 [4.4, 12.8] |
| ridge − random rotation, all | +9.1 [5.9, 12.6] | +8.5 [3.2, 14.4] | +7.6 [2.8, 12.4] |
| ridge − subject tokens, dark | −2.6 [−7.2, 2.1] | +4.6 [−2.6, 11.8] | −2.7 [−7.9, 2.6] |
| rotation − subject tokens, absent | +6.5 [2.1, 11.6] (p 0.001) | +2.9 [0, 9.5] | +8.1 [1.8, 15.7] (p 0.007) |

First run (`PER_REL=200`, 6,555 facts) for reference: 3B → 1.5B ridge 18.4%, rotation 13.3%, subject tokens
9.2%, token id 9.2%, random rotation 4.1% (98 misses).

Observation: the unlock beats token identity and a random map in every pair. On dark facts it does not beat
the subject-token control. Absent facts favour rotation over subject tokens in two pairs, on small n
(62–107 absent facts) and with many comparisons made.

## 8. Fold the unlock into S's weights

One dense closed-form edit of S's MLP `down_proj` at the unlock layer: rows = S's MLP activation at the subject
token; targets = Map(donor key) − S key on train-split misses; target 0 on the last token of every train fact
and on the subject token of facts S knows. Dual ridge, λ chosen on validation subjects. Donor = 3B. No L at
runtime.

| recipient | condition | train misses (in-sample) | test misses (new subjects) | test known kept |
|---|---|---|---|---|
| 0.5B (402 / 182) | runtime unlock, with L | 11.0% | 7.1% | — |
| | dense fold | 5.7% | 2.7% | 94.7% |
| | rank-32 fold | 3.7% | 3.3% | 97.0% |
| | shuffled-target fold | 1.2% | 1.6% | 98.5% |
| 1.5B (240 / 98) | runtime unlock, with L | 18.3% | 18.4% | — |
| | dense fold | 8.8% | 7.1% | 98.0% |
| | rank-32 fold | 6.7% | 5.1% | 98.4% |
| | shuffled-target fold | 5.0% | 8.2% | 98.4% |

Observation: the fold stores some of the facts it was fitted on, and does not generalise to new subjects
beyond the shuffled control.

## 9. Task ability with 3B as L

**Solved-problem overlap, MATH-500 subset (150).** Accuracy 0.5B 20.7%, 1.5B 38.7%, 3B 44.0%.
Of 0.5B's 31 solved: 26 also by 1.5B, 24 by 3B. Of 1.5B's 58: 47 also by 3B. 16 solved only by 3B.

**MATH steering** (s3 map rebuilt with 3B; tune 40 / test 110; same S-side directions as the 1.5B run):

| condition | all (110) | Δ vs base [95% CI] | 3B ok, S wrong (27) | S already correct (23) |
|---|---|---|---|---|
| base | 25.5% | | 14.8% | 91.3% |
| L → S (L14, ×1) | 22.7% | −2.7 [−9.1, +3.6] | 14.8% | 82.6% |
| random | 24.5% | −0.9 [−7.3, +4.5] | 18.5% | 87.0% |
| S-native (L10, ×4) | 11.8% | −13.6 [−21.8, −5.5] | 11.1% | 43.5% |
| transplant (L14, β 0.5) | 20.0% | −5.5 [−11.8, 0.0] | 11.1% | 73.9% |
| 3B itself | 41.8% | +16.4 [7.3, 26.4] | 100% | 82.6% |

**NQ steering** (tune 100 / test 300): accuracy 0.5B 10.0%, 1.5B 12.0%, 3B 16.8%.

| condition | all (300) | Δ vs base [95% CI] | 3B ok, S wrong (29) | S already correct (34) |
|---|---|---|---|---|
| base | 11.0% | | 0% | 97.1% |
| L → S (L14, ×1) | 8.0% | −3.0 [−5.7, −0.3] | 6.9% | 58.8% |
| random | 9.7% | −1.3 [−3.3, +0.7] | 3.4% | 79.4% |
| S-native (L10, ×1) | 7.7% | −3.3 [−6.0, −1.0] | 6.9% | 61.8% |
| transplant (L10, β 0.5) | 10.0% | −1.0 [−3.7, +1.7] | 13.8% | 67.6% |
| 3B itself | 17.7% | +6.7 [2.7, 10.7] | 100% | 70.6% |

## 10. Per-token mapping during decoding

S (0.5B) and 3B decode together; at every step 3B's state at L25 is mapped (ridge) and blended into S at layer
14: h ← (1 − β) h + β Map(h_L). Control: random linear map, same Frobenius norm and bias. 50 problems from
the §9 test slice (27 targets, 23 S-correct), greedy, 512 tokens.

| condition | targets (27) | S already correct (23) |
|---|---|---|
| β 0 (own decoding loop) | 37.0% | 82.6% |
| map β 0.1 | 25.9% | 69.6% |
| map β 0.3 | 29.6% | 78.3% |
| map β 0.6 | 29.6% | 43.5% |
| map β 1.0 | 3.7% | 13.0% |
| random β 0.3 | 22.2% | 43.5% |
| random β 0.6 | 0% | 0% |

Note: β 0 in this loop gives 37% on the "targets", which S got wrong in its stage-1 greedy run: batch and
padding nondeterminism (EXPERIMENTS.md §7.2).

## 11. Loop survey

GSM8K, the 200 test problems of `loop_diagnostic.py`, greedy, 256 tokens, same detector.

| model | loop rate | accuracy |
|---|---|---|
| SmolLM2-135M | 19.5% | 2.5% |
| SmolLM2-135M-Instruct | 20.5% | 0.5% |
| SmolLM2-360M | 23.5% | 1.0% |
| Qwen2.5-0.5B (base) | 7.0% | 26.0% |
| Qwen2.5-0.5B-Instruct | 0% | 36.5% |
| Qwen2.5-1.5B (base) | 0% | 8.0% |
| Qwen2.5-1.5B-Instruct | 0% | 23.5% |
| Qwen2.5-3B-Instruct | 0% | 61.0% |

## 12. Dense loop-edit port (lp_port.py, `FOLLOWUP=3`)

Same pipeline as EXPERIMENTS.md §5.17: L's trigger re-expressed through S's neurons by the label-free port LP
with no neuron limit; payload = S's own loop direction; strength 2; each control scaled to fire as strongly as
the real trigger on looping training tokens. Early NLL is under L, so the judge differs between donors.

**New pairs, n = 200:**

| S ← L (layer) | base | real port | shuffled targets | weights shuffled | random signs |
|---|---|---|---|---|---|
| 360M ← 1.5B (19) | 20.5% (1.23) | 9.0% (1.28) | 6.5% (1.26) | 34.5% (1.25) | 30.5% (1.27) |
| 135M-Instruct ← 1.5B (18) | 21.5% (1.05) | 12.0% (1.19) | 25.5% (5.10) | 6.0% (3.24) | 9.0% (1.92) |
| 360M ← 3B (19) | 20.5% (1.66) | 21.0% (1.74) | 9.0% (1.69) | 14.5% (1.67) | 54.5% (1.79) |
| 135M ← 3B (18) | 21.0% (1.90) | 38.5% (1.70) | 15.0% (2.23) | 28.0% (1.84) | 31.0% (1.98) |

Loop rate (early NLL).

**Original pair at n = 1,259** (135M ← 1.5B, every GSM8K test problem outside the 60-problem tune slice;
`LP_NTEST=1259 LP_NEXTRA=1`). Rule fixed before the run: loops below every null, early NLL within +15% of base.

| condition | loops | accuracy | early NLL |
|---|---|---|---|
| base | 22.5% | 1.3% | 1.43 |
| **real port (574 neurons)** | **10.1%** | 1.2% | 1.48 |
| port program on shuffled targets | 30.6% | 1.4% | 2.49 |
| real weights shuffled over the same neurons | 29.2% | 1.1% | 1.51 |
| same, seed 20 | 25.7% | 1.7% | 1.55 |
| real weights, random signs | 18.6% | 1.7% | 1.85 |
| same, seed 30 | 19.7% | 1.8% | 1.67 |

Result: passes the rule (8.5 points below the best null; NLL +3%). The published 21% → 10% reproduces at 6×
the sample for this pair. The method did not help with the 3B donor at n = 200.

## 13. Loop program in the shared subspace

No neurons. At S layer a: h ← h − g(h) · c|d_S| · unit(u), g = sigmoid((t·h − θ)/τ). Trigger t = Fisher LDA
direction (closed form) separating looping from productive tokens; θ = 95th percentile of t·h on productive
training tokens; τ = 0.1 sd. Conditions: S's own (t, u from S); fully mapped (t = W_{S→L} t_L, i.e. L's trigger
read through the map, u = Map(d_L)); two half-swaps; always-on mapped steering; nulls = random triggers and L
triggers fitted on labels shuffled across texts, read through the map. Strength chosen on the tune slice with
S's own gate (c = 2 in every run).

**Gate quality (held-out tokens, AUC):** S's own / mapped from L: 135M ← 1.5B 0.930 / 0.927; 360M ← 1.5B
0.896 / 0.906; 135M-Instruct ← 1.5B 0.905 / 0.926; 135M ← 3B 0.930 / 0.926. Cosine between the two trigger
directions: 0.27–0.54. Cosine between d_S and Map(d_L): 0.95–0.99.

**Loop rates, n = 200** (null range over 15 nulls):

| S ← L | base | S's own | fully mapped | L trigger + S payload | S trigger + mapped payload | always-on | nulls |
|---|---|---|---|---|---|---|---|
| 135M ← 1.5B | 21.0% | 14.5% | 19.0% | 25.0% | 23.5% | 13.5% (NLL +13%) | 16.0–43.5% |
| 360M ← 1.5B | 20.5% | 31.5% | 22.0% | 21.0% | 27.0% | 21.0% | 12.5–23.0% |
| 135M-Instruct ← 1.5B | 21.5% | 7.5% | 13.5% | 10.5% | 6.0% | 5.5% (NLL +48%) | 3.5–16.5% |
| 135M ← 3B | 21.0% | 14.5% | 24.5% | 21.0% | 19.0% | 12.5% | 16.5–42.5% |

(135M ← 3B has the same S and labels as 135M ← 1.5B, so its S's-own result is not independent.)

**135M ← 1.5B at n = 1,259** (`SL_NTEST=1259`, 5 nulls; same rule as §12):

| condition | loops | early NLL |
|---|---|---|
| base | 22.5% | 1.43 |
| S's own gated program | 17.6% | 1.41 |
| fully mapped | 19.2% | 1.43 |
| always-on mapped | 14.5% | 1.62 |
| null: random trigger ×3 | 26.6% / 31.0% / 46.5% | 1.41–1.48 |
| null: shuffled-label L trigger ×2 | 17.8% / 23.0% | 1.43 / 1.43 |

Result: neither gated program passes the rule (one null at 17.8%).

## Measurement note: n = 200 loop rates are too noisy

Two payloads with cosine 0.988, under the same gate, gave 14.5% and 23.5% loops (§13, 135M ← 1.5B). Content-free
edits of the §12 size gave 6–54.5%. At n = 200, differences under about 10 points should not be read; the two
n = 1,259 runs are the ones to use.

## Corrections to earlier claims (proposed, not yet applied)

1. **H3, representation side.** The L→S > S→L gap was cited as weak evidence for containment. §2 shows it is
   mostly width. Behavioural containment (solved-problem overlap) is unaffected and holds at 3B (§9).
2. **Limitations: "every model ≤ 1.5B".** Now up to 3B for the map, facts, chain and task tests.
3. **Fact transfer vs subject tokens.** Swap: the map beats subject tokens clearly at 3B ↔ 1.5B (§6).
   Unlock of dark facts: it does not (§7). The two tests should be described separately.
4. **Dense loop-edit port.** Reproduces at n = 1,259 for 135M ← 1.5B (§12), but did not help with the 3B donor
   and its n = 200 controls swing widely. Needs a "one pair" caveat, not a retraction.
5. **"Neurons have no one-to-one correspondence"** was stated from the literature; §5 now measures it on these
   models.
6. **Layer choice by geometry.** CKA / key R² pick a layer that loses up to 45% of fact transfer (§6).

## Open questions to discuss before updating the report

1. How to frame §12: a positive for one donor–recipient pair, and why it fails with the 3B donor (judge model
   differs; strength not tuned per pair; layer by relative depth).
2. Whether the subspace gate result (§13: detector transfers at AUC 0.93, behaviour change does not pass) goes
   in as a finding or a note.
3. Whether §4b (computed part holds on arXiv text, token identity does not) belongs in §4.2 of the report as a
   strengthening of H1.
4. Whether to rerun §12 on 360M ← 1.5B and 135M ← 3B at n = 1,259 before writing (about 45 min each).
5. Multiple comparisons in §7: the absent-fact result is p ≈ 0.001–0.007 among 18 comparisons per pair (54 in total).
