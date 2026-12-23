# Scientific judgment in v1.0.0

[Project README](../../README.md#is-the-agent-ready-for-use) · [Interactive report](explore.html) · [Locked protocol](protocol.md) · [Scores](scores.csv) · [Evidence](results.json) · [Verification](verify.py)

**Decision — keep planned validation as the recommendation.** The predeclared promotion criteria were lower mean test error, wins on at least three of five tasks and no deterioration after omitting any one task. Calibrated search won zero tasks. Its mean test MAE rose by 1.40% versus planned validation. The mean change was zero after omitting penguins and a 1.76% increase after omitting any other task.

## Which part mattered?

- **Competing hypotheses.** The scientist and reviewer proposed a fourth trial after three planned families. The competing proposal used the v0.9 validation error rule. They agreed six times. A separate reviewer compared the nine disagreements in randomized order. In four cases paired history was sparse. Five failed the confidence rule. No substitution was authorized. The code path that accepts a change was tested with fixtures only.
- **Baseline eligibility.** Every calibrated winner matched planned validation with the two baseline fits made eligible. On penguins, ridge validation MAE was 282.99 g versus 286.92 g for the planned kernel model. Held-out MAE rose from 239.01 to 255.79 g. All three repetitions shared the same split. The paired interval includes zero.
- **Forecast calibration.** Across the 15 selected fourth trials the model predicted an average validation gain of 10.90%. Observed gain averaged 0.71%. The mean absolute forecast error was 10.19 percentage points. No new feedback entered this test. Whether future corrections improve forecasts remains open.

## Test results

Each cell is mean absolute error across three paired repetitions. Compare within a row. Negative values in the final column favor v1.0. All labels describe policy comparisons on the same candidate menu.

| Prediction | Fixed | Planned | Uncertainty | v0.8 | v0.9 | Always correct | Eligible baselines | v1.0 | 95% paired interval, v1.0 minus planned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Penguins · g | 253.2822 | 239.0063 | 238.8825 | 239.0063 | 263.5980 | 275.2160 | 255.7923 | 255.7923 | -3.078 to 38.757 |
| Tips · USD | 0.8595 | 0.8595 | 0.8725 | 0.8595 | 0.8595 | 0.8595 | 0.8595 | 0.8595 | 0.000 to 0.000 |
| Geyser · min | 4.4230 | 4.4314 | 4.4539 | 4.4314 | 4.4483 | 4.4483 | 4.4314 | 4.4314 | 0.000 to 0.000 |
| Flights · thousands | 26.1965 | 26.1965 | 26.1965 | 26.1965 | 26.1965 | 26.1965 | 26.1965 | 26.1965 | 0.000 to 0.000 |
| Taxi · min | 6.0316 | 6.1383 | 6.0219 | 6.1383 | 6.1054 | 6.1054 | 6.1383 | 6.1383 | 0.000 to 0.000 |
| Mean error change | +0.81% | 0.00% | +0.01% | 0.00% | +2.03% | +3.00% | +1.40% | +1.40% | — |

The percentage row gives equal weight to each dataset after averaging the three seeds. Positive means higher error. Intervals use 2,000 paired resamples of measurement groups, bill amounts or moving blocks of up to seven ordered units. They cover sampling variation within a task. A zero interval here comes from identical predictions.

## Fresh data

Files came from the [Seaborn data repository](https://github.com/mwaskom/seaborn-data). SHA-256 hashes are recorded in results.json. The raw data are excluded from the release.

| Data | Contract and split | Train / validation / test |
| --- | --- | --- |
| [Palmer penguins](https://allisonhorst.github.io/palmerpenguins/) | Predict mass from species, island, bill and flipper measurements. Drop two missing outcomes and keep identical measurement tuples together. | 206 / 68 / 68 |
| [Restaurant tips](https://rdrr.io/cran/reshape2/man/tips.html) | Predict the tip before payment from bill amount, party size, day and meal. Remove one duplicate and hold bill amounts together. | 145 / 49 / 49 |
| [Old Faithful](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/faithful.html) | Estimate waiting time using eruption duration only. Use later records in source order. | 164 / 54 / 54 |
| [AirPassengers](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html) | Forecast monthly passenger volume on later months using calendar inputs alone. No previous passenger counts enter the features. | 86 / 29 / 29 |
| [NYC taxis](https://github.com/mwaskom/seaborn-data/blob/master/taxis.csv) | Random 900-row sample with seed 42. Exclude one nonpositive duration. Predict trip duration on later dates assuming both boroughs are available at pickup. The test spans seven pickup dates. | 552 / 172 / 175 |

## How the controller works

The [historical snapshot](../../lib/mlpipeline_calibration_seed.json) covers 21 previous datasets. The first 12 come from the [v0.8 seed](../../lib/mlpipeline_meta_seed.json). Four come from the [v0.8 study](../meta/results.json) and five from the [v0.9 study](../adaptive/results.json). Each historical recipe is represented by its mean validation MAE relative to that dataset's opening boosted model. Archive records with the target dataset identifier or shared split fingerprints are excluded. Repeated records count as one task.

1. Scale the current incumbent MAE by its opening MAE. Compare each historical recipe ratio with this fraction. A worse model yields zero gain since the incumbent can be retained. Cap gains at 50%. These forecasts are estimates from observational historical choices.
2. Adjust expected gain by the mean of previous realized minus forecast validation gains for that recipe, shrunk with five zero residuals. A new workflow freezes the snapshot at start.
3. On datasets containing both recipes, compute the average advantage of the competing proposal minus twice the standard error. Require a margin above one percentage point, at least five paired datasets, strictly positive differences on at least two thirds, and an independent vote for the change. This is a conservative heuristic. It does not imply a confidence level.
4. Evaluate the chosen fourth trial. Save its forecast error after Gate D. Only validation evidence informs future decisions. The separate comparison arm also fits the competing recipe for evaluation. The calibrated decision is made before either fourth result is supplied.

Every policy uses four candidate slots and the same two reference fits. Folds and preprocessing are training-only. The benchmark used 69 bounded AI decisions, five objective reviews and 356 candidate fits including folds. Seeds 17, 42 and 91 share one partition per task. All selections were frozen before one joint final test per dataset. This measures a bounded implementation of the policies. It does not measure an unrestricted agent or repeated retraining in production.

From the repository root with Python and NumPy installed, verify all 120 choices, MAEs, forecasts and paired intervals without fitting models or accessing the holdouts.

```bash
python3 benchmarks/calibrated/verify.py
```
