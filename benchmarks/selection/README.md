# Selecting models under uncertainty

[Return to the main README](../../README.md#does-uncertainty-aware-selection-help) · [Download the offline explorer](explore.html) · [Frozen protocol](protocol.md) · [Recorded evidence](results.json) · [Scores](scores.csv)

**Keep validation as the starting point.** In 12 paired runs the uncertainty-aware rule tied eight times and lost four times. Its equal-weight mean error increase was 2.09% and the median increase across tasks was 0.47%. Adding a challenger to this rule raised error by a further 4.79% on average across tasks. That entire difference came from Seoul.

## Data and held-out populations

Each source is from the UCI Machine Learning Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analyses, figures and error totals are derived from these records. Source archive SHA-256 hashes are in [results.json](results.json).

| Task | Source | Train | Validation | Test | Held-out units |
| --- | --- | ---: | ---: | ---: | --- |
| Price in USD | [Automobile, Schlimmer](https://doi.org/10.24432/C5B01C) | 115 | 44 | 42 | 6 makes |
| Slump in cm | [Concrete Slump Test, Yeh](https://doi.org/10.24432/C5FG7D) | 61 | 21 | 21 | 21 recipes |
| Area in hectares | [Forest Fires, Cortez and Morais](https://doi.org/10.24432/C5D88D) | 280 | 117 | 116 | 11 map cells |
| Rentals per hour | [Seoul Bike Sharing Demand, Easwaramoorthy](https://doi.org/10.24432/C5F62R) | 5,256 | 1,752 | 1,752 | 73 later dates |

The automobile study removed four missing prices and excluded make, insurance risk and normalized loss. Slump used the seven ingredients and excluded the record number, flow and compressive strength. Fire removed four exact duplicates and excluded location IDs. It is a retrospective estimate across locations using recorded conditions. Missing full dates preclude a chronological fire forecast. Seoul used calendar inputs only, excluding same-hour weather and operational status. The validated shift check covered eligible raw numeric inputs only. For Seoul this was hour of day. The identical hour mix does not rule out seasonal change.

## Controlled comparison

Each task used the same split across three runs with fresh AI contexts and paired estimator seeds 17, 42 and 91. All searches started with B0 and used four distinct candidates from the [same menu](../multi/menu.py). The first three trials explored three families. The optional challenger received the first three trials and development diagnostics without the original fourth proposal. A judge considered differing proposals in randomized order. This yielded four comparisons.

| Policy | Candidates | Ranking |
| --- | --- | --- |
| Validation | Original four | Validation MAE |
| Uncertainty | Original four | Adjusted score |
| Uncertainty + challenger | Same first three, adjudicated fourth | Adjusted score |
| Validation + challenger | Same first three, adjudicated fourth | Validation MAE |

The bounded runner used the controller's actual retention function, [fold generation](../../lib/mlpipeline_guard.py) and [ranking code](../../lib/mlpipeline_selection.py). Live Codex CLI decisions were constrained to candidate IDs. The benchmark always considered the challenger in the fourth slot. The general agent invokes it only for an eligible adaptive experiment requested by the reviewer. This comparison measures search and selection within the fixed menu. It does not measure performance across independently written end-to-end pipelines.

The runner reused identical fits within each task and seed. It performed 208 unique candidate and inner-fold fits, plus eight shared baseline fits and 104 AI decision calls. The backend reported `gpt-6.3-astra`. All candidates used training-only preprocessing, including median imputation, scaling and one-hot encoding where applicable. The agent reviewed the gates and all selected models reproduced their validation results. All four studies froze before a single joint test per dataset. No deployment was performed.

## Scores and uncertainty

| Test MAE ↓ | Validation | Uncertainty | Uncertainty + challenger | Validation + challenger | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automobile | 2,531.84 | 2,719.56 | 2,719.56 | 2,531.84 | −223.73 to +853.58 |
| Slump | 6.495 | 6.556 | 6.556 | 6.579 | −0.597 to +0.715 |
| Forest fires | 11.284 | 11.284 | 11.284 | 11.284 | 0 to 0 |
| Seoul | 480.790 | 480.790 | 572.882 | 572.882 | 0 to 0 |

The primary difference is uncertainty minus validation, in the outcome's native units. For each task we averaged test MAE across the three repetitions before calculating percentage change. Each task then received equal weight. Conditional intervals resample paired absolute errors by held-out unit, using 2,000 draws and seed 42. The Seoul calculation samples seven-day moving blocks and truncates to 73 days. Zero-width intervals indicate identical primary predictions. The two nonzero intervals include zero. Repetitions share test rows and the small number of groups limits precision.

The ranking uses training-only grouped or rolling folds. Each fold refits preprocessing. The estimated standard error is the sample standard deviation of the three scores divided by the square root of three. With an error metric, the adjusted score is the weighted mean of validation MAE and fold mean MAE plus 0.25 times the standard error inside the fold term. The validation weight was 0.5 in every task. No measured shift exceeded one. The higher-weight path is covered by unit tests.

## Reproduce the checks

From a checkout with NumPy installed, run the following command. It requires neither data downloads nor live AI access.

```bash
python3 benchmarks/selection/verify.py
```

The verifier recomputes the selections from the fold scores, aggregates the stored absolute errors by group, checks the final receipts and reproduces the intervals. The explorer is a standalone HTML file with the same data. Download and open it locally. Its weight control changes only the illustrative ranking. Never choose weights by optimizing against the displayed test results.
