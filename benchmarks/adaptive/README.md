# Adaptive experiment selection · v0.9.0

[Project README](../../README.md#can-memory-choose-better-experiments) · [Interactive results](explore.html) · [Prespecified design](protocol.md) · [All scores](scores.csv) · [Evidence](results.json) · [Verifier](verify.py)

**Use planned validation for now.** On five new datasets, adaptive search increased mean test MAE by **3.47%** versus planned validation. It recorded **0 wins, 6 ties and 9 losses** in 15 paired runs. Removing any single dataset still left an increase of 2.36% to 4.34%. The adaptive strategy remains opt-in.

## Five fresh datasets

Each task uses mean absolute error (MAE) in its original units. The four UCI sources are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are derived analyses. The [results file](results.json) includes download digests and eligible inputs.

| Source | Prediction and split | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| [ggplot2 diamonds](https://ggplot2.tidyverse.org/reference/diamonds.html) · [CSV mirror](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv) | Price in USD for unseen carat, cut, color and clarity combinations. Sample 1,600 rows with seed 42. Treat zero dimensions as missing. | 960 | 320 | 320 |
| [UCI garment employees](https://doi.org/10.24432/C51S6D) | Actual team productivity on later workdays. Use the management target, team, staffing, task duration, department and weekday. Exclude incentives and recorded idle time. | 711 | 253 | 233 |
| [UCI online news · Fernandes et al.](https://doi.org/10.24432/C5NS3V) | Article shares by the collection cutoff on later publication days. Sample 1,600 rows with seed 42. Omit URLs, exposure time and share-derived inputs. Articles have different exposure lengths. | 961 | 320 | 319 |
| [UCI Facebook metrics · Moro et al.](https://doi.org/10.24432/C5QK55) | Lifetime reach on later posting months. Use type, category, weekday, hour and paid status. Omit response metrics and page likes. | 309 | 96 | 95 |
| [UCI gas turbine emissions](https://doi.org/10.24432/C5WC95) | Concurrent NOx in mg/m³ from operating measurements, excluding CO. Use every 24th record in the chronological files. Actual timestamps are unavailable. | 919 | 306 | 306 |

## How the experiment works

Every policy has four distinct candidate slots, a common opening boosted model and two reference fits. Reuse identical training fits within each run. Fit preprocessing inside training partitions. The estimator seeds are 17, 42 and 91 on a shared split. The directed comparisons use the same [model menu](../../lib/mlpipeline_adaptive.py). The independent objective review at Gate A identifies a potential cost of MAE and a quartile to inspect. That review is shared across policies, so its separate effect is unmeasured.

1. **Planned validation** precommits to three distinct families using AI proposals. A scientist proposes a fourth trial after seeing the development evidence. A reviewer may replace it. The lowest validation MAE wins.
2. **Family only** uses weighted validation evidence from 16 earlier tasks. If the strongest historically improving family is missing, replace trial three before seeing any candidate scores. Repeat the fourth decision in a fresh context when that changes the evidence. Keep local validation ranking.
3. **Correction only** keeps the planned first three. Inspect the validation leader. When training MAE is below 60% of validation MAE, try a smoother model. Otherwise, when absolute signed error in the audited quartile exceeds overall MAE, try a model that captures local interactions. Otherwise try absolute-error boosting. Use the first untried recipe from the [declared sequence](protocol.md). This replaces the ordinary fourth choice.
4. **Baselines only** makes the already fitted training mean and scaled ridge eligible. These take precedence on exact ties.
5. **Adaptive** combines the family reservation, correction and baseline comparison. The default uses validation alone for retention. It spends the same four slots.
6. **Earlier approaches** include an AI plan fixed up front, stepwise scientist and reviewer reflection, uncertainty selection with or without an independent challenger, and v0.8 historical ranking. The optional challenger receives the first three trials without the original fourth choice. A judge compares competing proposals in randomized order.

This is a controlled comparison of policies, using real fits, bounded AI decisions and controller retention. The three initial planned recipes were fixed up front to isolate replacements. The v0.8 ranking and v0.9 allocation use the same 16 historical tasks here. The earlier v0.8 release shipped with 12. The [four additional summaries](../../lib/mlpipeline_adaptive_seed.json) come from its [completed comparison](../meta/results.json). No new result entered the prior during this study.

## Did each change help?

The five objective reviews and 178 other AI decisions led to 396 candidate fits including training folds, plus two reference fits per dataset. All 150 policy selections were fixed before opening any test set. Every task used a single joint final test. The sign of the error change below is positive for worse performance. The explorer reports the opposite measure, error reduction.

| Test MAE ↓ | Planned | Family | Correction | Baselines | Adaptive | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Diamonds · USD | **496.08** | 515.86 | **496.08** | **496.08** | 515.86 | -9.9223 to 53.1279 |
| Garment · ratio | **0.1041** | **0.1041** | 0.1123 | **0.1041** | 0.1123 | 0.0067 to 0.0106 |
| News · shares | **2,159.71** | **2,159.71** | 2,191.72 | **2,159.71** | 2,191.72 | -20.7955 to 111.7696 |
| Posts · reach | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 | 0.0000 to 0.0000 |
| NOx · mg/m³ | **13.07** | **13.07** | 13.59 | **13.07** | 13.59 | 0.2095 to 0.8044 |
| Mean error change | Reference | +0.80% | +2.67% | 0.00% | +3.47% | — |

## How did earlier approaches perform?

| Test MAE ↓ | Planned | Fixed | Reflection | Uncertainty | Uncertainty + judge | v0.8 | Adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diamonds · USD | **496.08** | 526.27 | 507.08 | **496.08** | **496.08** | **496.08** | 515.86 |
| Garment · ratio | 0.1041 | **0.1000** | **0.1000** | 0.1048 | 0.1048 | 0.1041 | 0.1123 |
| News · shares | **2,159.71** | **2,159.71** | **2,159.71** | **2,159.71** | **2,159.71** | **2,159.71** | 2,191.72 |
| Posts · reach | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 |
| NOx · mg/m³ | **13.07** | 13.25 | **13.07** | 13.59 | 13.59 | **13.07** | 13.59 |
| Mean error change | Reference | +0.69% | -0.35% | +0.93% | +0.93% | 0.00% | +3.47% |

Each cell averages the three runs on the same held-out rows. The primary comparison averages 100 × (1 − adaptive MAE / planned MAE) across tasks. Positive percentages favor adaptive. The paired 95% intervals are in original units for adaptive minus planned. Negative intervals favor adaptive. Resample groups or moving blocks of up to seven observed time units 2,000 times. With few time blocks, especially posting months, these intervals are descriptive. A zero interval occurs when models make identical predictions.

- **Memory crowded out a useful model.** In the first diamond run the agent reserved a forest, removing quadratic ridge. That increased held-out MAE by $59.36 in this run. The second reservation kept quadratic ridge, and the winner stayed the same.
- **The correction rule replaced a valuable trial.** In eight runs the ordinary fourth choice was absolute-error boosting (B2) and won. The correction rule tried a different model each time. It gave up all eight wins, accounting for 2.67 percentage points of the 3.47% overall increase.
- **The objective review exposed a tradeoff.** For the highest-share quarter of news articles, mean underprediction fell from 6,630 to 6,080 shares. For the lowest quarter, mean overprediction rose from 727 to 1,039. Overall MAE increased 1.48%. These are descriptive slice results. The agent kept the original metric.
- **Neither baseline displaced a winner.** Competing with the training mean and scaled ridge cost no additional trial slots. Their eligibility had zero effect on test error here.

## Reproduce the calculations

Run the following from the repository root with Python and NumPy. The verifier uses aggregate losses, validation records and frozen historical summaries. It does not fit models, query a model service or reopen a test set.

```bash
python3 benchmarks/adaptive/verify.py
```

Download [explore.html](explore.html) and open it locally to switch datasets, seeds and comparison policies. The sensitivity control recomputes the reported average with one dataset omitted. The stored model decisions are fixed.
