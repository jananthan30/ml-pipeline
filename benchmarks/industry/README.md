# Seven methods on 30 public datasets

[Explore every comparison](https://jananthan30.github.io/ml-pipeline/industry.html) · [Frozen protocol](https://github.com/jananthan30/ml-pipeline/blob/f93d908/benchmarks/industry/protocol.md) · [Machine-readable results](results.json) · [Task definitions](tasks.py)

We evaluated seven configurations on identical partitions of each dataset. Each of 30 one-use receipts covers all seven frozen finalists. The local run produced 120 marimo notebooks and 30 completed 16-step ledgers. The AI running this release reviewed each phase across the suite, with the decisions recorded in `results.json`. The shipping CSV command separately calls Codex at four gates for each user study.

## Findings

| Compared with | v1.2 wins / ties / losses | Mean classification accuracy | Median fit + validation | Median v1.2 time ÷ other |
|---|---:|---:|---:|---:|
| v1.2 balanced | — | 72.48% | 0.469 s | 1.00× |
| v1.1 model menu | 7 / 16 / 7 | 71.20% | 0.089 s | 4.62× |
| CatBoost | 21 / 0 / 9 | 72.16% | 0.041 s | 13.11× |
| LightGBM | 21 / 0 / 9 | 71.82% | 0.020 s | 22.74× |
| XGBoost | 21 / 0 / 9 | 71.98% | 0.026 s | 20.24× |
| FLAML | 20 / 0 / 10 | 70.22% | 6.008 s | 0.08× |
| AutoGluon Tabular | 15 / 0 / 15 | 70.80% | 1.561 s | 0.32× |

Each dataset has one vote. Wins use its prespecified metric. Accuracy averages the 16 classification tasks, using 0.5 for binary probabilities. Fit-time ratios are computed within each dataset before taking the median. They can differ from ratios of column medians. The sum of all measured v1.2 fit-and-validation times was 49.68 s against 22.02 s for the earlier model menu.

| Primary metric | Tasks | v1.2 wins / ties / losses vs. v1.1 |
|---|---:|---:|
| Mean absolute error, lower wins | 14 | 4 / 5 / 5 |
| Average precision, higher wins | 12 | 2 / 8 / 2 |
| Macro F1, higher wins | 4 | 1 / 3 / 0 |

The classification gain was **1.28 percentage points**. A descriptive 95% paired bootstrap interval across classification tasks was +0.01 to +3.08 points. Glass identification and Titanic survival contributed most of that change, with only 43 and 111 test rows respectively. The median regression MAE ratio was 1.00. Giving a tie half credit, the win share against v1.1 was 50% with a 95% task-bootstrap interval of 38.3–61.7%. The median paired time ratio was 4.62× with an interval of 4.40–5.30×. Intervals use 10,000 task resamples with seed 17. They describe variation in this suite. Repeated splits, different hardware and longer budgets remain untested.

The portfolio won validation on 15 datasets, the linear baseline on nine, and shallow boosting on six. The portfolio tried a two-model blend when two configurations completed. Fourteen portfolio nominations used a blend. The global validation winner can still be linear or shallow boosting. On AutoBi and Seatbelts even the selected validation score trailed a dummy predictor. On flights, a small validation improvement became a slight test loss in average precision (0.90766 → 0.90585). Validation ranking is imperfect. Keep the final test independent.

## Scale and timing

| Source | Eligible, deduplicated rows | v1.1 seconds | v1.2 seconds | v1.2 peak process RSS |
|---|---:|---:|---:|---:|
| movies | 56,657 | 1.82 | 4.72 | 722 MiB |
| dataCar | 67,469 | 4.84 | 9.39 | 1,007 MiB |
| flights | 327,337 | 11.18 | 15.68 | 763 MiB |

Apple M1, 8 GB, macOS, Python 3.11.15. Two dataset workers ran concurrently for most of the study. One thread was requested per fit, with CPU-only methods. We timed model-specific preprocessing, fitting, selection and validation. We excluded shared inspection, imports, AI calls, figures, serialization and reload checks. Individual prediction timings use one holdout batch per method normalized to 1,000 rows. Peak RSS samples the current Python process every 20 ms and includes retained allocations from previous fits. Small or short peaks can be missed. The results are unsuitable for capacity guarantees.

- The historical comparison imports the model fits from [v1.1.0](https://github.com/jananthan30/ml-pipeline/tree/6251a717542eb5bd6cf809ba384eb72d369b5ae3). Every method shares corrected data handling and the same available inputs. v1.1 selects among linear, shallow boosting and Extra Trees. v1.2 replaces the last candidate with a portfolio. Both time their own dummy and linear fits.
- v1.2 uses all three optional boosters, three training folds when feasible, a soft eight-second search target and one validation comparison. Time is checked between fits. An active fit and the final refit can overrun. The single boosters each use 64 rounds. [FLAML](https://github.com/microsoft/FLAML) searches LightGBM, XGBoost and Extra Trees. [AutoGluon Tabular](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html) uses GBM, CAT, XGB, RF and its own ensemble selection. Both use six-second search targets and the shared validation split. These are short CPU configurations with different workloads. No general AutoML leadership follows from this experiment.
- Profiles, exclusions and the optional search use training data. Seven tasks use ordered cuts. Biopsy and sleepstudy use subject groups. Other tasks group identical inputs when present, otherwise use a seeded random partition. Exact duplicates are removed within partitions. Identical feature and outcome rows can also represent different observations. This matters especially on TitanicSurvival where 875 repeated records were removed. Each task’s counts are published.
- [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) provides the public research sources. The page links to the documentation for each. The flights task predicts arrival delays over an hour for completed flights using departure information, ordered by scheduled departure hour. Time indices in Computers, Seatbelts and Smarket preserve source order. Cross-sectional association tasks do not imply causal or operational validity. Check source-specific permissions before redistributing data.
- During development, missing saved defaults and a frozen estimator interface required retrying incomplete fits. AutoGluon’s macro-F1 spelling also required a correction. Successful stored fits were reused. These corrections preceded Gate C and all final scoring. Timings describe successful runs. The seven-arm study did not compare the effect of AI review itself.

## Reproduction

Use a fresh work directory on a trusted machine. Install dependencies from [requirements.txt](requirements.txt) in a separate Python 3.11 environment. Mac users need an OpenMP runtime for the optional boosters. The installed ML Pipeline CLI is independent of this release harness.

```bash
export src="$PWD"
export PYTHONPATH="$src/lib:$src/benchmarks/industry"
export suite="$src/benchmarks/industry"
export work="$(mktemp -d)"
export LEGACY="$work/legacy.py"
git show 6251a717542eb5bd6cf809ba384eb72d369b5ae3:lib/mlpipeline_csv.py > "$LEGACY"
cd "$work"
python -m pip install -r "$suite/requirements.txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 BLIS_NUM_THREADS=1 MPLBACKEND=Agg
python "$suite/download.py"
python "$suite/study.py" A
```

The research harness is phase-based. Have the AI reviewer inspect each task’s phase JSON, ledger, notebooks and figures under `studies/<dataset>/ml_pipeline/`. After a passing review the agent records its reasoning with `python "$suite/study.py" approve A "review reason"`. Substitute the actual reason and corresponding phase. Run B for preparation, C for fitting and D for the single joint test, with review after each phase. The study runner accepts a list of dataset names after the phase letter for disjoint workers. Never rerun a consumed test. Results can vary with machine, package and budget.

Run `python "$suite/results.py" --review` before recording Gate D to check receipts and phase evidence. After the final review, `python "$suite/results.py"` regenerates the aggregate data, requirements and demo in your checkout. To rebuild the page from the published results alone, run `python benchmarks/industry/results.py --page` from the repository root. Bootstrap arrays are ordered as point estimate, lower and upper bounds. For routine use the [one-command CSV workflow](../../README.md#run-your-own-csv) handles all four reviews automatically.
