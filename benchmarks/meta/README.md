# Can scientific memory improve model selection?

[Back to the project](../../README.md#does-scientific-memory-help) · [Offline explorer](explore.html) · [Scores](scores.csv) · [Results and decisions](results.json) · [Frozen design](protocol.md)

**Keep planned validation as the starting point.** Adding memory changed zero of 12 selections and reduced test error by **0.00%** on four fresh UCI tasks. All 12 comparisons tied. The uncertainty option lowered error by 1.58% and uncertainty with the challenger by 3.13% versus planned validation. The fixed plan led by 5.62%. Those percentages average relative changes across four datasets, with equal weight per dataset. The advantage of the fixed plan came from one task and reversed when air quality was left out.

## Where the data came from

The UCI Machine Learning Repository distributes these sources under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are derived analyses. The results file includes SHA-256 hashes for each source archive.

| Study | Population and allowed information | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| [Combined Cycle Power Plant · Tüfekci & Kaya](https://doi.org/10.24432/C5002N) | Output in MW from four simultaneous readings. Sample 2,000 observations from sheet one with seed 42, drop one exact repeat, keep matching measurements together. | 1,199 | 400 | 400 |
| [Student Performance · Cortez](https://doi.org/10.24432/C5TG7T) | Portuguese final grade after term two. Use G1, G2, past failures and school context. Exclude absence totals. Group by the 13 student matching fields. | 389 | 130 | 130 |
| [Air Quality · De Vito](https://doi.org/10.24432/C59K5F) | Estimate noon CO in mg/m³ from five metal oxide sensors and temperature and humidity on later days. Treat −200 as missing and discard 64 missing outcomes. No other reference gas values. | 196 | 65 | 65 |
| [Appliances Energy Prediction · Candanedo](https://doi.org/10.24432/C5VC8G) | Wh at six-hour checkpoints on later dates. Use hour, weekday and eight temperature or humidity observations from ten minutes earlier. | 329 | 108 | 112 |

These are deliberately scoped prediction tasks. Power is conditional on operating conditions, air is concurrent sensor calibration, and the grade task assumes the second-period grades are already available. None measures a broader deployment setting.

## What was compared

Every policy starts from the same boosted model B0 and has four distinct trials from the [shared model menu](../multi/menu.py). A trial uses training-only imputers, scaling and categorical encoders. Estimator seeds are 17, 42 and 91. A matching candidate within a run reuses the same fit. The mean and scaled ridge baselines are recorded on validation only.

| Policy | Decision rule |
| --- | --- |
| Fixed | Precommit a four-model path before scores. |
| Execution | Have the scientist choose the next trial after observing the previous results. |
| Reflection | Add an independent review of each next trial. |
| Planned · v0.6 and v0.7 default for planned runs | Reserve three distinct families, adapt the last choice, retain the lowest validation error. |
| Uncertainty · v0.7 option | Rank the same models using validation and three training-only folds. |
| Planned or uncertainty with challenger | Blindly propose and arbitrate an alternative for the final slot. Reuse the same path for both selectors. |
| Meta · v0.8 | Apply the historical adjustment to the four planned candidates. |

The benchmark uses fresh bounded AI choices and the controller's retention code. It compares the policies under common conditions. It does not replay historical binaries, measure an unrestricted coding agent or test whether letting the planner see the prior improves proposal generation. The live meta agent also shows the aggregate prior to its planner. Challenger and uncertainty are optional and independent of memory.

## What the agent learned

The [frozen seed](../../lib/mlpipeline_meta_seed.json) contains 104 trials from 26 runs on 12 different datasets. It combines [five planning tasks](../multi/README.md), the yacht, CPU and real estate prototype, and [four selection tasks](../selection/README.md). Each entry carries a source report digest, dataset ID, split details, hypotheses, validation scores and an independently measured final MAE. The prototype's earlier report is identified by its digest. The transfer function consumes validation evidence only.

1. For each family, measure its validation MAE relative to the opening family, subtract one and clip to ±0.5. Average repeated family trials within a run, then runs within a dataset.
2. Weight each source by the reciprocal of one plus the absolute log₂ ratio of training counts, the absolute log₂ ratio of input counts and two for a split-type mismatch. Count each dataset once per family pair.
3. With at least three independent sources, add 0.25 × opening validation MAE × weighted historical difference to the local ranking score. Negative values favor the family. A missing comparison contributes zero. Holdout scores, hypotheses and free text stay outside the calculation.

The opening family and related variants receive no adjustment. All 12 sources opened with boosted trees. There were 11 sources for forests, 12 for kernels and four for quadratic regression. A different opening family needs relevant local history. This is an observational prior. A family tested on easier tasks can appear better even after normalization. The weight was fixed before the first candidate was fitted.

| Mean test MAE ↓ | Fixed | Execution | Reflection | Planned | Uncertainty | Planned + judge | Uncertainty + judge | Meta | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Power · MW | 2.8788 | 2.8413 | 2.8413 | **2.8258** | **2.8258** | **2.8258** | **2.8258** | **2.8258** | 0.0000 to 0.0000 |
| Final grade · points | **0.8873** | **0.8873** | **0.8873** | **0.8873** | **0.8873** | **0.8873** | **0.8873** | **0.8873** | 0.0000 to 0.0000 |
| CO · mg/m³ | **0.3839** | 0.5076 | 0.5076 | 0.5076 | 0.4755 | 0.5076 | 0.4440 | 0.5076 | 0.0000 to 0.0000 |
| Appliances · Wh | **59.0761** | **59.0761** | **59.0761** | **59.0761** | **59.0761** | **59.0761** | **59.0761** | **59.0761** | 0.0000 to 0.0000 |

The experiment recorded 222 AI decisions and 276 candidate fits including training folds. All four test sets were scored exactly once. The paired intervals are zero because both selectors picked identical fitted artifacts in every run. They say nothing about equivalence on unseen tasks.

Each policy cell averages MAE over the three runs of one dataset. The primary result is the mean across datasets of 100 × (1 − meta MAE / planned MAE). An improvement is positive. The paired intervals resample whole groups or moving blocks of seven observed dates 2,000 times with seed 42. They describe uncertainty within each test set. The four tasks are the independent comparisons. Results from repeated seeds share holdouts.

- **Air quality exposed a gap in the search.** The fixed plan proposed fully grown randomized trees to capture sensor interactions. That candidate won all three fixed runs. Its mean test error was 0.3839 mg/m³ versus 0.5076 for planned validation and meta, a 24.37% reduction. The planned search never tried that forest. A ranking rule can only choose from the candidates it sees.
- **Household electricity revealed a tradeoff.** In run 17 the forest reduced average underprediction in the highest-use validation quartile from 123.19 to 71.89 Wh. Overall error rose from 49.08 to 53.57 Wh. The agent kept the kernel model under the agreed objective. A future peak-demand study would need to define that cost up front.
- **The simplest air-quality model deserved a place in the search.** Scaled ridge achieved 0.5040 mg/m³ on validation, narrowly ahead of the best planned candidate at 0.5066. Ridge was a reference only, so its test performance is unknown.
- **The power task shows the limit of family-level memory.** Two forests were the leading validation candidates in each run. Both received the same adjustment, so memory could never distinguish them.

## Scientific memory in the agent

Use a stable dataset ID even when the file changes name or the split changes. Use the UCI number for these public datasets, such as `uci:294`. Use a private opaque label for proprietary data. The default archive is `.mlpipeline-memory.sqlite` in the project. Use `--memory` to share an archive across project directories.

The controller pins a numeric snapshot at the start and excludes the current ID and matching partition fingerprints. A changed split under a new ID can evade that exclusion. Always reuse the ID for related copies. Current-run hypotheses, checks, outcomes, validation trials, selection and the verified test metric are recorded locally after Gate D. Keep the database private because descriptions and hypotheses may contain project details. Only numeric transfer estimates are provided from prior studies to the planner. Unsupported metrics use the requested local selection rule.

## Verify without training

From the repository root with Python and NumPy installed, run

```bash
python3 benchmarks/meta/verify.py
```

The verifier checks the seed digest and task separation, recomputes all 96 selections and held-out MAEs, and reproduces the intervals from grouped error sums. It uses no row-level targets or model calls. The [interactive report](explore.html) runs locally after download.
