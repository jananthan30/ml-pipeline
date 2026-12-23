# Capital Bikeshare · controlled decision benchmark

[Return to the main walkthrough](../../README.md) · [Open the trial data](results.json) · [Inspect the daily error ledger](daily-errors.csv)

**Question.** Does adding a fresh critic improve forecasts when both strategies have the same number of training trials? The primary comparison is reflection versus execution only. The original plan provides a separate reference.

## What changed

- **Original plan** used one live AI call to specify trials 2–4 before any validation scores. The starting configuration was fixed.
- **Execution only** called the scientist after each of the first three trials. Each call received the common brief, shared reference scores and that workflow’s own prior validation diagnostics.
- **Reflection** used the same scientist protocol plus a fresh critic before each new fit. The critic saw the proposed settings and matching evidence. It agreed twice and changed the last proposal. Models and trial history stayed separate.

The benchmark used a dedicated runner with the repository’s artifact retention, rewind, insight and guard functions. AI decisions were bounded parameter choices. After human approval of the study design, AI reviewed the remaining gates for all three workflows. This isolates search behavior from differences in data preparation, code generation and manual approval delays. The comparison does not benchmark three complete end-to-end agent sessions.

## What stayed fixed

- Hadi Fanaee-T, [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, 2013, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the 17,379 rows of [hour.csv from the UCI archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip). The archive digest is in [results.json](results.json). The chart, segments and daily errors are derived from these data.
- Fanaee-T, H. and Gama, J. [Event labeling combining ensemble detectors and background knowledge](https://doi.org/10.1007/s13748-013-0040-3).
- Train January 2011–March 2012 (10,821 hours), validate April–June 2012 (2,182), test July–December 2012 (4,376). The 165 unrecorded timestamps were left absent. Calendar dates determined the boundaries.
- Predict the citywide count at the beginning of the recorded hour. Use year, month, hour, season, holiday, weekday, workday and day of year. Extended features add elapsed days, week index, hour by workday and weekday, and sine/cosine terms for daily and annual cycles. No same-hour weather, rider counts, record ID, or holdout history.
- HistGradientBoostingRegressor with seed 42, learning rate 0.08, L2 regularization 1 and early stopping disabled. Trial one used 15 leaves, 150 iterations, minimum leaf size 20, squared error and the base calendar. Floor predictions at zero. The calendar, mean and ridge references are shared and outside the four-fit budget.
- Growth adjustment multiplies 2011 training counts by the ratio of 2012 to 2011 first-quarter mean counts raised to the chosen exponent. A setting of 50 means an exponent of 0.50. The ratio comes only from training. It can reflect temporary weather or growth and has no causal interpretation.
- The selected models minimize validation mean absolute error (MAE). There were no ties. Each serialized winner reproduced its recorded validation metrics before the final freeze. The three model hashes and holdout fingerprint are in the results. No final outcome changed the selection.

## What happened

| Workflow | Fit selected | Test MAE | Test RMSE | Mean signed error | AI selection time | Fit time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4 | 49.72 | 77.92 | −11.82 | 11.63 s | 1.01 s |
| Execution | 3 | 52.44 | 80.49 | +1.23 | 31.41 s | 0.71 s |
| Reflection | 4 | 51.45 | 82.08 | +0.40 | 59.45 s | 0.67 s |

Mean signed error is predicted minus observed. Small net bias can hide large misses in opposite directions. Reflection produced the smallest absolute overall bias and the largest RMSE. The original plan used a wider combination of features, loss and capacity. The experiment cannot isolate the contribution of each of those changes.

Times sum the planning and review calls or fitting operations within an arm. They exclude shared preparation, audit, scoring and reporting. The [results](results.json) include the CLI-reported model identifier and token totals. Calls used the same Codex CLI (0.177.4), low reasoning effort, fresh contexts and read-only mode. Duration and token totals are observations from this run.

## Check the evidence

Run from the repository root. The first command needs only Python. With NumPy installed, the second also reproduces the paired interval. Neither command touches the original holdout.

```bash
python3 benchmarks/bike/verify.py
python3 benchmarks/bike/verify.py --interval
marimo edit benchmarks/bike/inspect_trials.py
```

The ledger contains hours and sums of absolute errors for each day. Divide accumulated errors by accumulated hours. The paired interval uses 2,000 resamples of consecutive seven-day blocks with replacement, seed 42, truncated to 184 calendar days. It preserves the same dates for both workflows. The 2.5th and 97.5th percentiles are −3.77 and +1.52 rentals per hour. The interval captures variation across dates in this period. It omits variability from rerunning the agents and from other datasets.

Workday peaks mean 07–09 and 16–18 inclusive. Other workday MAE is derived after scoring from the weighted remainder of overall, peak and nonworkday totals. This additional breakdown is descriptive.

[Download the offline HTML](explore.html) to switch hours, choose a trial and compare the scientist’s proposal with the reviewer’s reasoning. The notebook uses Marimo and Matplotlib. The study ran on Python 3.11, scikit-learn 1.6.1, NumPy 1.26.4, pandas 2.2.3, Matplotlib 3.11.2 and Marimo 0.26.1.
