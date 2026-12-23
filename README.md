# ml-pipeline

**Give a coding agent a prediction problem and a way to check its own work.** The scientist runs experiments, an independent reviewer can challenge the next decision, and Python checks the evidence before the workflow advances.

[New model selection results](#does-uncertainty-aware-selection-help) · [Planning study](#does-planning-improve-reflection) · [Bike forecast](#does-reflection-help) · [Run a study](#start-an-autonomous-study) · [Install the skill](#install) · [Inspect the safeguards](#hook-and-runtime-checks)

```mermaid
flowchart LR
  A["Inspect and define"] --> B["Prepare and split"]
  B --> C["Train and validate"]
  C --> D{"Independent review"}
  D -->|Revisit data| B
  D -->|Test a hypothesis| C
  D -->|Accept| E["Analyze errors"]
  E --> F["Freeze and test once"]
  F --> G["Report and monitor"]
```

The full workflow has [16 steps](skills/ml-pipeline/references/autonomous.md). An idea can arise at any step. The agent records the evidence, proposes a check and schedules it for the right time. After the final freeze, new ideas belong to a future study.

## Does uncertainty-aware selection help?

**The new controller can check whether a candidate performs consistently across three training folds.** Enable it with `--selection uncertainty`. The separate `--challenger` flag invites an independent alternative when the reviewer requests an eligible follow-up experiment. Both options work with autonomous gates.

[Explore all 12 paired runs](benchmarks/selection/explore.html) · [Study design and sources](benchmarks/selection/README.md) · [Download scores](benchmarks/selection/scores.csv)

Download the explorer and open it in a browser. Choose a task and seed, then move the validation weight slider. Watch which model ranks first and compare the recorded decisions. The slider uses development scores only. No AI calls, training or new test evaluations are needed.

**Validation alone remains the default.** In four fresh UCI studies the uncertainty rule increased mean error by **2.09%** with equal weight per task. It changed four of twelve model selections. All four changes increased error on unseen data.

| Test MAE ↓ · average of three runs | Validation alone | Uncertainty | Uncertainty + challenger |
| --- | ---: | ---: | ---: |
| Car price · USD | **2,531.84** | 2,719.56 | 2,719.56 |
| Concrete slump · cm | **6.495** | 6.556 | 6.556 |
| Forest fire area · hectares | 11.284 | 11.284 | 11.284 |
| Seoul bike rentals · per hour | **480.79** | **480.79** | 572.88 |

<details>
<summary><strong>What did the challenger change?</strong></summary>

The challenger disagreed with eight of twelve proposals for the last trial. The judge accepted four alternatives. Only two changed the final model, both in Seoul. In the first run, switching from randomized trees to absolute-error boosting reduced validation error from 324.88 to 287.24 rentals per hour. On later dates, the miss grew from 422.78 to 572.88. The example shows why the final test stays sealed until selection is complete.

</details>

<details>
<summary><strong>How does the ranking work?</strong></summary>

The controller combines the ordinary validation metric with the mean of three training-only folds, adjusted by one quarter of their standard error. For error metrics, variability raises the ranking score. For metrics being maximized, variability lowers it. Validation gets 50% weight, rising to 75% when a specified numeric predictor's mean shifts by more than one training standard deviation. This is a ranking heuristic. The original metric remains the final evaluation measure.

Each candidate uses the same frozen fold plan. Whole groups stay together, and temporal folds fit on earlier records. Each candidate needs three extra fits. The final artifact still comes from full training. See the [agent instructions](skills/ml-pipeline/references/autonomous.md#selection-protocol).

</details>

<details>
<summary><strong>How can I verify the comparison?</strong></summary>

Run this command from the repository root with Python and NumPy. It checks the 48 recorded selections and test scores and recomputes the paired intervals from saved error totals.

```bash
python3 benchmarks/selection/verify.py
```

[Open the evidence](benchmarks/selection/results.json) · [Inspect the ranking implementation](lib/mlpipeline_selection.py)

</details>

## Does planning improve reflection?

**Version 0.6 adds a planner and reserves three trials for distinct model families.** The execution agent fits the models, an independent reviewer checks the evidence, and insight memory carries both successes and failed hypotheses into the next decision. A finding can start at any step. Once the solution is frozen, new ideas are saved for a future study.

We tested four strategies on five real UCI datasets. **Planned reflection won once, tied four times and lost zero times** against each of the other strategies. Average error fell by 0.75% when each dataset counted equally. The median change was zero.

| Held-out MAE ↓ | Original plan | Execution only | Reflection | Planned reflection |
| --- | ---: | ---: | ---: | ---: |
| Abalone · rings | 1.5176 | 1.5176 | 1.5176 | **1.4610** |
| Airfoil · dB | 2.1344 | 2.1344 | 2.1344 | 2.1344 |
| Concrete · MPa | 3.4370 | 3.4370 | 3.4370 | 3.4370 |
| Auto MPG · miles per gallon | 4.7332 | 4.7332 | 4.7332 | 4.7332 |
| Red wine · quality points | 0.4634 | 0.4634 | 0.4634 | 0.4634 |
| AI calls across the five searches | 5 | 15 | 30 | 35 |

[Explore all 80 trials offline](benchmarks/multi/explore.html) · [Read the methods and data credits](benchmarks/multi/README.md) · [Inspect the recorded decisions](benchmarks/multi/results.json)

Download the HTML file and open it locally. Select a dataset, strategy and trial to inspect the hypotheses, reviewer comments, error curves and memory. It works offline without training models or calling an AI service.

<details>
<summary><strong>Why did the new workflow win on abalone?</strong></summary>

All four strategies tried the same kernel model. The older three also tried a boosted tree model that looked slightly better on validation. They chose the tree. Planned reflection used a trial on a different family, skipped that tree and kept the kernel model. On 835 held-out examples, the kernel model made 3.73% less absolute error.

This single selection reversal accounts for the entire average gain. Independent reviewers kept all 30 proposed choices in this comparison. The data give us little reason to expect a consistent advantage from the extra calls.

</details>

<details>
<summary><strong>How do the four capabilities work together?</strong></summary>

1. **Planner** uses the task, data profile, baselines and prior observations to propose three distinct modeling approaches.
2. **Execution agent** implements each approach and records the result. With budget remaining it can test a further hypothesis after review.
3. **Reviewer** evaluates the evidence at every step, requests corrections and checks that a new family represents a meaningful change.
4. **Insight memory** tracks observations, checks and outcomes across trials. A change to preparation invalidates the plan and the incumbent.

For ordinary projects, use `--mode autonomous --strategy planned` to delegate all four gates. The existing reflection strategy remains the default. The benchmark used a bounded search runner with shared preparation to isolate model choice.

</details>

## Does reflection help?

We ran three search strategies on the same [UCI Bike Sharing data](https://doi.org/10.24432/C5W894). The task was to forecast **hourly rentals from the calendar at the start of each hour**. All three started with the same model and had four candidate fits each.

**The original plan had the lowest overall error.** The reviewer improved on execution alone by 1.89% in this run. The estimated difference was −0.99 rentals per hour, with a paired 95% interval of −3.77 to +1.52. The interval includes zero, so a consistent advantage remains unproven.

| Workflow | How the next trial was chosen | Validation MAE | Final MAE ↓ | AI calls |
| --- | --- | ---: | ---: | ---: |
| Original plan | Fixed start and three trials planned up front | **47.08** | **49.72** | 1 |
| Execution only | Scientist used past validation results | 51.47 | 52.44 | 3 |
| Reflection | Independent reviewer checked each new proposal | 50.80 | 51.45 | 6 |

MAE is the average absolute miss in rentals per hour. Lower is better. AI calls count experiment selection and review in this controlled comparison. A full study includes additional work at each step.

![Original plan led overall, execution led at commute peaks and reflection led during other workday hours](benchmarks/bike/scorecard.png)

<details>
<summary><strong>What did the reviewer catch on the last trial?</strong></summary>

The scientist proposed growing larger trees, from 15 to 31 leaves. The reviewer spotted a sign change. After the model adjusted older training counts for growth in demand, it went from underestimating workday peaks by 31 rentals per hour to overestimating them by 42. The reviewer kept the smaller trees and switched the training objective from squared error to absolute error, the metric used to select the winner.

| Validation trial | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| Original plan | 62.13 | 51.47 | 58.83 | **47.08** |
| Execution only | 62.13 | 54.74 | **51.47** | 54.59 |
| Reflection | 62.13 | 54.74 | 51.47 | **50.80** |

That change reduced validation peak bias to about +12. On future dates, the reflection model missed commute peaks by more than either alternative. Better validation bias did not guarantee better future peak forecasts.

</details>

<details>
<summary><strong>Which hours changed the answer?</strong></summary>

| Test segment | Hours | Original | Execution | Reflection |
| --- | ---: | ---: | ---: | ---: |
| Workday peak | 741 | 86.89 | **84.60** | 95.39 |
| Other workday | 2,220 | 33.99 | 35.33 | **29.05** |
| Weekend or holiday | 1,415 | **54.95** | 62.45 | 63.59 |

Reflection gained 6.28 rentals per hour against execution on nonpeak workday hours and lost 10.79 at peaks. If peak availability drives a decision, define that priority before selecting the model.

</details>

<details>
<summary><strong>How did you keep this comparison fair?</strong></summary>

We used one ordered split, seed 42, the same calendar inputs, the same initial candidate and four fits per strategy. A common runner handled preparation and scoring. The AI decision policy changed between strategies. During inspection, the agent found that casual and registered rentals added up to the target in every training row. We excluded both counts and same-hour weather because they would be unavailable at forecast time. We froze all three selections before one joint evaluation on the final 4,376 recorded hours.

This is one comparison of candidate selection after shared preparation. It does not estimate run-to-run variation or the effect of independently repeating all 16 steps. The reviewer added three calls and about 28 seconds compared with execution alone.

</details>

**Explore all twelve trials** in the [interactive Marimo notebook](benchmarks/bike/inspect_trials.py) or download [the standalone HTML explorer](benchmarks/bike/explore.html) and open it locally. Both read the recorded results without fitting models or calling an AI service.

```bash
python3 benchmarks/bike/verify.py
marimo edit benchmarks/bike/inspect_trials.py
```

[Study methods and costs](benchmarks/bike/README.md) · [Trial settings and observations](benchmarks/bike/results.json) · [Daily errors](benchmarks/bike/daily-errors.csv)

## Start an autonomous study

Use a dedicated project directory with a dataset you are authorized to process. The controller runs
on macOS or Linux with Python 3.10+ and an authenticated Codex CLI supporting `exec --output-schema`.
Prepare the project's Python environment first, including marimo, matplotlib, pandas, numpy and
the modeling libraries you need. From a checkout of this repository, run

```bash
python3 lib/mlpipeline_agent.py --project /path/to/study run \
  --mode autonomous --strategy planned --experiments 4 \
  --objective "Use events.csv to predict next-week cancellations for unseen accounts. Use only signup-time features. Maximize average precision."
```

Choose the model selection rule before starting. The example above uses the default `--selection validation`. Add `--selection uncertainty` to enable the three additional training folds per candidate. Add `--challenger` independently to request a blind alternative when the reviewer proposes an eligible adaptive trial. The challenger adds one call and a separate judge adds another when proposals differ. Neither can extend the experiment budget. Planned search requires at least four slots with the challenger enabled.

The objective should name the data, outcome, population and prediction time. A new run uses an
empty or absent `ml_pipeline/` in the project. Each step invokes a workspace-writing scientist and
a fresh read-only reviewer. The default reflection strategy uses 32 calls on a clean single pass. Planned exploration needs at least three experiments and 45 calls for its three initial trials. The example allows a fourth reviewed trial if requested by the reviewer. Usage and charges follow
your CLI configuration. Review [data access and trust boundaries](SECURITY.md) before use.

| Workflow | How it advances |
| --- | --- |
| Manual skill | The host asks you at every gate. No controller required. |
| `--mode supervised` | AI review and automated checks run first. You approve each gate. |
| `--mode autonomous` | The controller advances after successful review and checks. It pauses on ambiguity, failed verification or exhausted budgets. |

```bash
python3 lib/mlpipeline_agent.py --project /path/to/study status
python3 lib/mlpipeline_agent.py --project /path/to/study resume
# For the indicated pending supervised gate only
python3 lib/mlpipeline_agent.py --project /path/to/study resume --approve A
# After addressing a reported blocker
python3 lib/mlpipeline_agent.py --project /path/to/study resume --feedback "Use the signup timestamp as the cutoff."
```

### How an insight changes a run

Suppose the error analysis at step 13 reveals a customer identifier that recurs across partitions.
The reviewer can request a new check at step 6. The controller invalidates gates B and C, discards
the old model selection, and returns to the split with the evidence and the proposed check.
The scientist records whether the hypothesis was supported, rejected or inconclusive. The reviewer
checks that result. A finding from inspection can also be scheduled for a later step without a rewind.

At step 12 the reviewer can request another experiment with a concrete hypothesis. The controller
retains the best candidate under the chosen selection rule, preferring the earlier candidate on ties.
The original validation metric and the ranking score are both preserved.
The scientist must account for uncertainty and compare with both baselines before proposing a winner.
After validation error analysis, the controller freezes the retained artifact and holdout. Subsequent
insights go to the next study. A completed score can be reviewed after interruption. An incomplete
test reservation cannot be retried. No step deploys or publishes a model.

The defaults are `--experiments 10`, `--patience 3` consecutive non-improving proposals and
`--max-calls 120` across all resumes. The per-call timeout defaults to 900 seconds. Put
`--timeout` before the subcommand. The revision caps for phases A through D are 3, 3, 10 and 2.
These are controller limits. A single scientist invocation may run multiple training operations.

Inspect `ml_pipeline/REPORT.md` for decisions, validation history and insights. The step ledger
is `ml_pipeline/PIPELINE.md`. The resumable state, complete work and review history, hashes and
budgets live in `ml_pipeline/workflow.json`. The [step contract](skills/ml-pipeline/references/autonomous.md)
describes every output. Existing host instructions requiring human approvals still apply. The installer
preserves older global instructions and warns about conflicts.

### Offline verification

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r tests/requirements-dev.txt
.venv/bin/python -m unittest discover -s tests
```

The offline unit tests use scripted responses to check decisions, recovery and guards.
The separate bike benchmark used live Codex decisions and real model fits.

## Install

**Claude Code**

```
/plugin marketplace add jananthan30/ml-pipeline
/plugin install ml-pipeline@ml-pipeline
```

The skill activates automatically on any ML training/tuning/evaluation task, or invoke it
directly with `/ml-pipeline`.

**Codex CLI**

```
codex plugin marketplace add jananthan30/ml-pipeline
codex plugin add ml-pipeline@ml-pipeline
```

**Kimi Code CLI** (or Codex without plugins)

```bash
git clone https://github.com/jananthan30/ml-pipeline && cd ml-pipeline && ./install-other-tools.sh
```

Copies the skill into `~/.codex/skills/` and `~/.kimi-code/skills/` and appends an
enforcement section to each tool's global `AGENTS.md`.

## Manual skill

- **Strict order, no skipping** — the split happens *before* feature engineering and
  preprocessing; all fitting uses training data only; the test set is touched exactly once.
- **You stay in control** — at each gate the agent explains, in plain language, what it
  did, what it found (with figures), and what comes next, then waits for your explicit OK.
  "Just train it" gets the risk explained and requires a logged override.
- **See everything** — [marimo](https://marimo.io) notebooks as the workbench, matplotlib
  figures saved to `ml_pipeline/figures/`, each explained in 1–2 plain sentences.
- **Resumable** — `ml_pipeline/PIPELINE.md` tracks every step and approval, so a new
  session continues where the last one stopped.

## Hook and runtime checks

In Claude Code the plugin ships hooks. Before any command, file write, or notebook edit runs, a
`PreToolUse` hook scans the code and **denies**: any fitting before Gate A; model training before
Gate B; evaluating on the test split before Gate C; fitting on the test split, ever. A denied call
tells the agent exactly which steps are missing — so "just train it" fails closed until you have
approved the gate. A `PostToolUse` hook warns when a metric looks too good to be honest or a split
ignores class balance or time. And at step 6 the agent switches to `guard.split()` /
`guard.final_test()`, a small runtime library that drops duplicates, refuses random splits on
temporal data, and lets the frozen test set be scored exactly once.

It also refuses to let understanding be skipped. `guard.profile()` writes a data profile — column
kinds, missingness, duplicates, class balance, temporal coverage, and **leakage suspects** — and
`guard.eda_figures()` draws the required figures with explanations computed from the data. Gate A
can't be recorded without them; Gate B can't be recorded without a written model rationale (traits
→ baseline → candidates → what was ruled out and why → metric). The hook also flags five patterns for review, including a neural net on a small table, a random split on temporal
data, a non-group split on grouped data, accuracy as the selection metric on an imbalanced target,
and resampling before the split.

Prove it on the **canary**: `examples/canary/canary.csv` has an expected honest ceiling of 0.80
accuracy. Use `mlpipeline_canary.verdict` to account for finite test sizes. `ML_PIPELINE_ENFORCE=0` switches enforcement off for non-ML
projects. Codex and Kimi get the same rules as instructions (no hook support there).

## License

Apache-2.0
