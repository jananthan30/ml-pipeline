# Four strategies on five real datasets

[Main walkthrough](../../README.md#does-planning-improve-reflection) · [Interactive results](explore.html) · [Frozen protocol](protocol.md) · [Recorded evidence](results.json) · [Error totals](absolute-errors.csv)

**Planned reflection tied on four tasks and won one.** The equal-weight average reduction in mean absolute error (MAE) was 0.7467% against each comparator. The median was 0%. Each strategy ran once per dataset. The evidence supports keeping planned exploration available as an option.

## Five independent holdouts

The source files are from the UCI Machine Learning Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source links credit their creators. Archive hashes are in [datasets.py](datasets.py). Scores, trial histories, error totals and charts are derived from the source data.

| Source and target | Raw | Train | Validate | Test | Split unit |
| --- | ---: | ---: | ---: | ---: | --- |
| [Abalone](https://doi.org/10.24432/C55C7W), Nash et al. · shell rings | 4,177 | 2,507 | 835 | 835 | Matching measurements |
| [Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C), Brooks et al. · scaled sound pressure | 1,503 | 890 | 310 | 303 | Angle, chord and velocity across frequencies |
| [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67), Yeh · MPa | 1,030 | 603 | 199 | 203 | Concrete recipe across ages |
| [Auto MPG](https://doi.org/10.24432/C5859H), Quinlan · city-cycle mpg | 398 | 244 | 65 | 89 | Model years in order |
| [Wine Quality](https://doi.org/10.24432/C56S3T), Cortez et al. · red wine quality | 1,599 | 815 | 272 | 272 | Matching chemistry |

Exact duplicates removed amounted to 25 concrete and 240 red wine records. The target for wine is an ordered score, treated as numeric. Auto MPG omitted vehicle names, used origin as a category and filled missing horsepower with the training median. We used only the training preview for exploratory outcome statistics and checked it against the subsequent guarded split. Split IDs stayed out of the model. Year was an available vehicle attribute. All preprocessing was fitted on training rows and serialized with the estimator.

## What ran

The comparison used 80 independent candidate fits, plus one training-mean predictor and one scaled ridge reference per dataset. The experiments used direct AI decisions from fresh read-only Codex CLI sessions, a common fixed [menu](menu.py) of 12 configurations, a shared [executor](trials.py) and the repository's planning, memory, retention and test safeguards. All tasks shared the same four search policies, seed 42 and starting model B0. The bounded benchmark tested model selection. It did not measure 20 independent agent sessions writing their own data preparation and model code.

| Policy | Decision rule after B0 | AI calls | Sum of call durations |
| --- | --- | ---: | ---: |
| Original plan | Precommit to three choices without seeing scores | 5 | 50.06 s |
| Execution only | Choose after each validation result | 15 | 135.66 s |
| Reflection | Ask an independent critic to keep or replace each proposal | 30 | 321.63 s |
| Planned reflection | Plan two additional families up front, use memory and review each proposal, then adapt freely on trial four | 35 | 397.52 s |

These durations include concurrent calls and exclude shared work. They measure accumulated selection time. Codex CLI 0.177.4 reported `gpt-6.3-astra` at low reasoning effort for all 85 calls. The same menu was available in every policy. No policy received another policy's trial results. The AI assessed Gates A through D with deterministic evidence checks under delegation. All 20 winners were reloaded and verified on validation. Every winner beat both reference models on validation. All five studies were frozen before any final scoring. There was one joint scoring receipt per dataset. No deployment was attempted.

## Where the result came from

| Task | Selected by the three older policies | Selected by planned reflection | Older test MAE | Planned test MAE | Older test RMSE | Planned test RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Abalone | B2 | K1 | 1.5176 | 1.4610 | 2.2820 | 2.1798 |
| Airfoil | B0 | B0 | 2.1344 | 2.1344 | 2.9667 | 2.9667 |
| Concrete | F1 | F1 | 3.4370 | 3.4370 | 5.0917 | 5.0917 |
| Auto MPG | K2 | K2 | 4.7332 | 4.7332 | 6.1911 | 6.1911 |
| Red wine | F1 | F1 | 0.4634 | 0.4634 | 0.5988 | 0.5988 |

**Abalone.** All strategies tried K1, an RBF support vector regressor. B2, a boosted tree model trained with absolute error, won validation 1.3470 to 1.3654 wherever it appeared. Planned reflection tried B0, K1, F2 and K3. It never tried B2. On the test set K1 finished ahead of B2 by 0.0567 rings. The other three strategies chose identical winners across all tasks.

**Airfoil.** The highly flexible forest nearly eliminated training error and still scored worse on unseen validation conditions. The retained starting model prevented a regression.

**Auto MPG.** K2 climbed from 2.5039 validation MAE to 4.7332 on later vehicles. No strategy avoided this shift. Check errors by year and prioritize a new temporal validation study before deployment.

**Review and memory.** The two review-based strategies logged 30 critiques. Zero changed the proposed model ID. The planner constrained eligibility in advance. The experiment cannot separately attribute the single gain to memory, the planner or review.

## Verify without training

From the repository root, use Python and NumPy.

```bash
python3 benchmarks/multi/verify.py
```

The script verifies trial budgets, selected candidates and test MAE, then recomputes the paired intervals from saved sums of absolute errors. Each row in the ledger identifies one held-out unit with an anonymous index and observation count. The calculation resamples units with replacement in 2,000 draws, seed 42. Each draw keeps the same units for both models and divides by the resampled observation count.

The primary comparison is planned minus reflection. The paired 95% interval for abalone is −0.1017 to −0.0127 rings. The four other intervals are zero-width at zero because the selected predictions agree. There were only three test years for Auto MPG. The intervals condition on the chosen models and observed units. They do not measure how often the AI would select each configuration on another run. The summary averages the percentage reduction in each task with equal weights. Absolute errors in different units are never pooled.

## Study code

[Inspection](01_eda.py), [preparation](02_prep.py), [experiments](03_model.py) and [evaluation](04_eval.py) are the Marimo notebook templates used in per-dataset study directories. They depend on local state, input archives and reviewed gate receipts. For an offline view use [explore.html](explore.html). For your own data start the [managed controller](../../README.md#start-an-autonomous-study).

The experiment used Python 3.11, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.6.1, Matplotlib 3.11.2, xlrd 2.0.2 and Marimo 0.26.1. The [decision adapter](decisions.py) restricts AI responses to the menu. [Estimator definitions](models.py), [checks](audit.py), [joint scoring](scoring.py) and [export](export.py) are included. Raw inputs and trained artifacts stay out of git.
