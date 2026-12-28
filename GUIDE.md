# ML Pipeline guide

[Quick start](README.md) · [Your own CSV](#run-your-own-csv) · [Research](#explore-the-research) · [Advanced controller](#start-an-autonomous-study) · [Manual workflow](#manual-skill)

**From a CSV to a tested model, inside your coding assistant.** Tell the plugin what to predict. It inspects your data, compares models locally, asks your chosen host to review four gates and tests the selected model once. Follow all 16 steps in a live report.

[**Install for Codex**](https://jananthan30.github.io/ml-pipeline/#codex) · [**Install for Claude Code**](https://jananthan30.github.io/ml-pipeline/#claude) · [Watch the real run](https://jananthan30.github.io/ml-pipeline/watch.html) · [Play without installing](https://jananthan30.github.io/ml-pipeline/#play) · [Explore 30 datasets](https://jananthan30.github.io/ml-pipeline/industry.html)

[![Watch a real Codex run on the Seeds dataset](docs/social-preview.png)](https://jananthan30.github.io/ml-pipeline/watch.html)

## Install

Choose your host on macOS or Linux. You need Git, curl, [uv](https://docs.astral.sh/uv/) and the signed-in host CLI. Claude Code hooks also require Python 3. The [installer](install.sh) checks prerequisites, downloads the v1.4.0 checkout, prepares isolated Python dependencies and registers the plugin. Keep its local marketplace directory in place. Host usage limits and charges apply.

**Codex**

```sh
curl -fsSL https://raw.githubusercontent.com/jananthan30/ml-pipeline/v1.4.0/install.sh | sh -s -- codex
```

**Claude Code** · Claude completed both sample studies in v1.4.0, with the same held-out scores as Codex. [Run records](benchmarks/hosts/#claude-code-in-v140)

```sh
curl -fsSL https://raw.githubusercontent.com/jananthan30/ml-pipeline/v1.4.0/install.sh | sh -s -- claude
```

<details>
<summary><b>Already have the plugin or prefer a marketplace install?</b></summary>

If Codex reports that the marketplace is registered from a different source, inspect `codex plugin marketplace list`. To replace your old ML Pipeline source, remove that registration with `codex plugin marketplace remove ml-pipeline` and repeat the pinned install above. The installer leaves conflicting Codex registrations alone. Claude Code can repoint an existing ML Pipeline marketplace to the new checkout.

With prerequisites already installed, the current Claude Code marketplace command follows the repository default branch.

```text
/plugin install ml-pipeline --marketplace jananthan30/ml-pipeline
```

</details>

Open a new session and paste this prompt. The plugin includes the real [Seeds CSV](docs/examples/seeds.csv).

> Use ML Pipeline to run the bundled Seeds example in fast mode. Handle all gates autonomously.

For your own file, try “Use ML Pipeline to predict delivery_hours from orders.csv at checkout. Split by ordered_at, exclude delivered_at and final_status, and handle all gates autonomously.”

Training runs locally. Your host receives field names, the objective and study summaries for review. Use only data approved for that host. The launcher prints the live report path and stops on failed checks or unavailable reviews. No extra provider login or automatic deployment is needed. See [security and data flow](SECURITY.md).

## What happened in the real runs?

| Codex in fast mode | Selected model | Validation | Held-out test | Study time |
|---|---|---:|---:|---:|
| Wheat variety · 210 rows | Logistic regression | 0.9771 macro F1 | **0.9344 macro F1** | 35.1 s |
| CPU performance · 209 rows | Extra Trees | 36.83 MAE | **27.51 MAE** | 35.0 s |

Each completed study used four live Codex reviews and 42 test rows. Higher macro F1 and lower mean absolute error are better. Times exclude startup and initial prompt translation. The first CPU attempt took another 18.7 seconds before Gate B stopped it. The agent spotted missing evidence for how identical computers were grouped. The guard now checks that identical inputs never cross partitions in that split and reports the overlap count.

[Read the seven run records, limitations and data credits](benchmarks/hosts/) · [Download the 41-second video](docs/plugin-demo.mp4) · [Inspect a sample report](https://jananthan30.github.io/ml-pipeline/sample.html)

<details open>
<summary><b>What changed in v1.4.0?</b></summary>

**Rerun older studies if their data has patient or account numbers, dates stored as text, or a two-class text target.** Their scores can change.

1. Issued numbers such as `mrn`, `ssn` and `account_no` now group the split, so one patient cannot be in both training and test. In a synthetic study this lowered average precision from 0.836 to an honest 0.235.
2. `guard.split` stops on dates stored as text unless you pass `time_col`. Two-digit years and an unsettled day and month order stop the study.
3. The leak screen catches amounts and reasons filled in for one class only. It no longer drops honest categories when the target is rare.
4. A near-perfect single predictor is left out with a printed reason, even when it is legitimate. `--keep` returns it.
5. Whole-number predictors such as income are no longer mistaken for IDs. `?`, `-` and similar cells count as missing in a column of numbers.
6. Two-class studies choose the scored class from the training rows and show it. `--positive` overrides the choice.
7. `--time day --keep store_id` forecasts later days for the same stores.
8. Drift and quality alerts allow for batch size, and serving treats JSON booleans, empty text and infinities as training does.
9. In Claude Code only your own reply approves a gate, and commands that only read, print or commit text pass. [How approval works](#hook-and-runtime-checks)

</details>

<details>
<summary><b>What changed in v1.3.0?</b></summary>

1. One install command per host checks prerequisites.
2. The installed skill turns a prediction request into a bounded study. The CLI accepts short requests such as `ask "Predict price from homes.csv"`.
3. Explicit delegation lets AI handle Gates A through D without manual prompts.
4. The CSV worker calls the selected native CLI and never switches providers after a failure.
5. The plugin launcher uses uv to isolate Python 3.11 and its dependencies.
6. A local report refreshes during the study and stops refreshing on completion or a block.
7. The [interactive installer](https://jananthan30.github.io/ml-pipeline/#install) provides host-specific commands and a copyable sample prompt.
8. The [recorded demo](https://jananthan30.github.io/ml-pipeline/watch.html) shows a real classification study, captions and a transcript.

</details>

## Try it with no setup

Can you beat the agent? [Make three picks](https://jananthan30.github.io/ml-pipeline/#play) before you see the test results. The game replays recorded v1.0 studies in your browser. It needs no account, upload or API calls.

## Run a sample locally

On macOS or Linux with Python 3.11+, Git, curl, [uv](https://docs.astral.sh/uv/) and a [signed-in Codex CLI](https://github.com/openai/codex), paste this block into your terminal. It creates a new folder and runs fast mode on 2,000 synthetic examples. Live reviews send column names and aggregate evidence to Codex and may incur charges.

```bash
demo=$(mktemp -d ./ml-demo.XXXXXX) &&
curl -fsSL https://raw.githubusercontent.com/jananthan30/ml-pipeline/v1.4.0/examples/canary/canary.csv -o "$demo/canary.csv" &&
uvx --from git+https://github.com/jananthan30/ml-pipeline@v1.4.0 ml-pipeline run "$demo/canary.csv" --target y --mode fast
```

Open `canary-study/ml_pipeline/index.html` inside the new `ml-demo.*` folder. Look at the validation scores, the frozen model’s test score and the reasons behind the four reviews. The [sample data](examples/canary/) includes deliberate label noise. The report uses average precision, which measures ranking quality and differs from accuracy.

**How did your first run go?** [Share feedback](https://github.com/jananthan30/ml-pipeline/issues/new?template=first-run.yml) without posting data or credentials. If you found the project useful, [star it on GitHub](https://github.com/jananthan30/ml-pipeline) to find it again.

## Does more search help?

**v1.2 balanced won 7, tied 16 and lost 7** against the v1.1 model menu on the same corrected splits. Mean accuracy across 16 classification datasets rose from **71.20% to 72.48%**. Median paired fit-and-validation time rose **4.62×**. Use `--mode fast` for quick studies and balanced mode to explore more models. The added search helps some datasets and hurts others.

| Opponent | v1.2 wins / ties / losses | Median paired time, v1.2 ÷ opponent |
|---|---:|---:|
| [v1.1](https://jananthan30.github.io/ml-pipeline/industry.html?method=v1.1&task=fgl) | 7 / 16 / 7 | 4.62× |
| [AutoGluon](https://jananthan30.github.io/ml-pipeline/industry.html?method=AutoGluon&task=flights) | 15 / 0 / 15 | 0.32× |
| [FLAML](https://jananthan30.github.io/ml-pipeline/industry.html?method=FLAML&task=email) | 20 / 0 / 10 | 0.08× |
| [CatBoost](https://jananthan30.github.io/ml-pipeline/industry.html?method=CatBoost&task=movies) | 21 / 0 / 9 | 13.11× |
| [LightGBM](https://jananthan30.github.io/ml-pipeline/industry.html?method=LightGBM&task=dataCar) | 21 / 0 / 9 | 22.74× |
| [XGBoost](https://jananthan30.github.io/ml-pipeline/industry.html?method=XGBoost&task=HousePrices) | 21 / 0 / 9 | 20.24× |

Wins use mean absolute error, average precision or macro F1. Each dataset has one vote. Lower time ratios are faster. The short CPU study used all three optional boosters, fixed 64-round single models and six-second targets for AutoGluon and FLAML. Timings exclude AI calls and common preparation. The largest task had 327,337 usable rows. [Protocol, uncertainty, limitations and all 210 results →](benchmarks/industry/README.md)

<details>
<summary><b>Where did the score change?</b></summary>

- [Glass identification](https://jananthan30.github.io/ml-pipeline/industry.html?task=fgl) improved from 0.481 to 0.615 macro F1. The test had 43 rows.
- [Baseball salaries](https://jananthan30.github.io/ml-pipeline/industry.html?task=Hitters) improved from 173.12 to 146.96 mean absolute error.
- [House prices](https://jananthan30.github.io/ml-pipeline/industry.html?task=HousePrices) worsened from 10,544 to 12,411 mean absolute error.
- [NYC flights](https://jananthan30.github.io/ml-pipeline/industry.html?task=flights) showed a small validation gain that reversed on the final test. More search can overfit validation.

Pick a dataset in the [interactive report](https://jananthan30.github.io/ml-pipeline/industry.html), sort by score, runtime or memory and copy a link to your comparison. The browser uses recorded results. No upload, sign-in or AI usage is needed.

</details>

## Run your own CSV

Use Git, [uv](https://docs.astral.sh/uv/) and a signed-in [Codex CLI](https://github.com/openai/codex) or [Claude Code](https://code.claude.com/docs/en/cli-reference). The CLI defaults to Codex. Pass `--host claude` for Claude Code. In the folder containing your CSV, replace the filename and target below.

```bash
uvx --from git+https://github.com/jananthan30/ml-pipeline@v1.4.0 ml-pipeline run orders.csv --target delivery_hours --mode fast
```

In a checkout, run `./ml-pipeline doctor --host codex` or `./ml-pipeline doctor --host claude` to check the runtime and sign-in without a model request. Then use `./ml-pipeline run orders.csv --target delivery_hours` or `./ml-pipeline ask "Predict delivery_hours from orders.csv" --host claude`. The plugin and checkout launcher use uvx. The CLI sentence form accepts predict, classify or estimate followed by a target, from, using or in, and a CSV path. Use the host assistant for free-form requests. To install from the checkout into a virtual environment, run `python -m pip install .` once.

**Open `orders-study/ml_pipeline/index.html`** during the run. It refreshes every two seconds and shows the validation comparison, selected model, test score, AI decisions and elapsed time. The same folder contains four editable marimo notebooks, figures, a Markdown ledger, machine-readable evidence and the fitted preprocessing and model pipeline named in `inference.json`. The command leaves the CSV unchanged and refuses to overwrite a previous study. No model is deployed.

<details open>
<summary><b>Choose speed or deeper search</b></summary>

| Mode | Search | Best use |
|---|---|---|
| `--mode fast` | Linear, shallow boosting, Extra Trees | Quick first run with the corrected data boundary |
| `--mode balanced` (default) | Up to three training folds and an eight-second portfolio target | Check whether alternative tree models or a blend help |
| `--mode best` | Up to five folds, two promoted configurations, 60-second target | Explore a wider search space when training time is available |

The basic install uses scikit-learn. To reproduce the full model menu from a checkout, install the open-source boosting extras. On macOS, install OpenMP with `brew install libomp` if needed.

```bash
python -m pip install '.[boost]'
ml-pipeline run orders.csv --target delivery_hours --mode balanced --threads 1 --seconds 8
```

The portfolio tries Extra Trees and the available LightGBM, CatBoost and XGBoost engines. It promotes promising settings, tries bounded numeric interactions and missing indicators, and stops weaker configurations after losing folds. `--threads` and `--seconds` govern the portfolio only. A fit in progress and the final refit can exceed the time target. `search.json` shows which engines ran, the fold scores and why search stopped.

**How the v1.2 search improvements work together**

1. The worker reserves partitions without using label values. Data profiling, feature exclusions and type inference use training rows. One frozen test receipt protects the final result.
2. Optional boosters compete with the built-in tree model.
3. The training-fold leader gets a second configuration with changed leaf size or depth, more trees and engineered inputs.
4. Losing candidates can stop early between folds.
5. Cross-validation uses the training partition, honors declared groups and respects chronological cutoffs.
6. A blend is eligible only if its out-of-fold score beats both candidates.
7. Compute limits bound search breadth and parallelism.
8. The portfolio checks classification temperature scaling on out-of-fold probabilities. The selected model gets validation diagnostics in `uncertainty.json`. Time splits omit the exchangeable bootstrap. Intervals after selection are descriptive.

The outer validation comparison still lets a simpler model win. Only the chosen model sees the final test in a normal CSV study. Run `ml-pipeline monitor orders-study/ml_pipeline next.csv` to check an incoming batch. The [serving guide](deploy/README.md) covers the authenticated prediction endpoint, container, alerts and rollback.

</details>

<details>
<summary><b>Which columns should I use?</b></summary>

The default question is a same-row estimate from available predictors. Use only features available at the intended prediction time. Set the split explicitly for time or repeated subjects, and exclude future information even when the column name looks harmless.

```bash
ml-pipeline run orders.csv --target delivery_hours --time ordered_at --group customer_id --drop delivered_at --drop final_status --objective "Estimate delivery hours at checkout for a later cohort of customers."
```

- `--time` takes ISO timestamps, or dates such as 31/01/2024 when the column settles which part is the day. It holds out later dates. The guard refuses a split that cuts through an entity when grouping is also required. Two-digit years are refused, because 03/04/24 can be read three ways. A column named as a date of birth, such as `birth_date` or `dob`, does not set the split unless you pass it to `--time`.
- `--group` keeps an entity entirely within a partition. The launcher recognizes common ID names and unambiguous timestamp columns. A numeric `response_time` is treated as a measurement. Check these guesses in the contract.
- `--drop` can be repeated. Suspected leakage, IDs, free text and high-cardinality categorical columns are screened out automatically. The terminal and the report list every column left out with the reason.
- `--keep` returns a screened column to the predictors, since a strong legitimate predictor can also be flagged. A kept entity column still sets the split, except on a split by date: `--time day --keep store_id` predicts later days for the same stores, and the contract says how much of the test holds stores that are new. Use it only for values known at prediction time. It can be repeated.
- `--positive` names the class to score when the target has two classes.
- A cell such as `?`, `-` or `unknown` counts as missing in a column that otherwise holds numbers.
- `--objective` supplies context to the reviewer. The CSV path uses the fixed tasks and metrics below. For custom objectives or engineered features, use the [general agent](#start-an-autonomous-study).
- `--output` names a **new** study directory. A hard stop preserves the existing report and reason. Resolve the issue before starting a new study. Never reuse a consumed test set for tuning.

</details>

<details>
<summary><b>What happens at the four gates?</b></summary>

| Gate | What the AI checks | Local safeguards |
|---|---|---|
| A · Prediction | Target, available information, exclusions and metric | Data profile, EDA, contract and figures |
| B · Preparation | Split, training-only transforms and model rationale | Partition fingerprints and group or time boundaries |
| C · Selection | Baselines, validation scores and model choice | Best validated artifact retained, errors analyzed before freeze |
| D · Evidence | Single test result, reproducibility and monitoring | Receipt, reloaded predictions and artifact hashes |

The default CSV run makes four AI calls on a clean pass. Use `--experiments 4` to let the reviewer request a shallower booster or larger tree leaves and reassess Gate C. The default cap is five AI calls. Use `--max-calls` to set a hard cap and `--timeout` for seconds per call. A refusal, failed check, incomplete review or exhausted budget stops the run. A passing audit never grants permission to deploy.

Continuous numeric targets with more than 20 distinct values use mean absolute error. Binary targets use average precision for one class, chosen from the training rows and shown in the report: the larger number, the affirmative label such as `yes`, or otherwise the rarer class. Set `--positive` to choose it yourself. Releases up to v1.3.0 always scored the last class in sorted order. Other classification targets up to 20 classes use macro F1. The agent compares a regularized linear model, shallow boosting and an alternative tree candidate against a dummy reference. Low-cardinality numeric regression, text, images, custom forecasting and less conventional tasks belong in the general workflow.

</details>

<details>
<summary><b>Where does my data go?</b></summary>

Model fitting and artifact generation are local. The CSV reviewer receives column names, the stated objective, step summaries and aggregate diagnostics. The launcher does not attach the CSV to the prompt. Each review uses a temporary directory and the selected CLI’s existing authentication. Codex runs read-only with `--ignore-user-config`. Claude Code uses print mode with tools disabled and structured output. Model and usage charges may apply. Only process data and metadata authorized for that provider. See the [trust boundaries](SECURITY.md) before use.

</details>

## Did batching the reviews save time in v1.1?

[**Compare the runs and read the AI gate decisions →**](https://jananthan30.github.io/ml-pipeline/efficiency.html)

**45 → 4 live AI calls per study.** The median paired speedup was **10.86×** on three small real datasets. Both arms selected byte-identical fitted models on each dataset.

| Dataset | v1.0 | v1.1 | Speedup | Same held-out result in both arms |
|---|---:|---:|---:|---|
| Wine cultivars | 311.10 s | 26.13 s | 11.91× | Macro F1 of 1.000 on 36 wines |
| Iris species | 311.73 s | 28.76 s | 10.84× | Macro F1 of 0.9666 on 30 flowers |
| New York ozone | 326.40 s | 30.06 s | 10.86× | Mean absolute error of 8.04 ppb on 23 later dates |

<details>
<summary><b>How to read these numbers</b></summary>

Both controllers ran the same fixed Python operations, splits and candidate menu. We measured one pass per dataset per version, including AI waiting time. The v1.0 controller used a bounded adapter for step-by-step AI interpretation and review. v1.1 used AI at four gates. This isolates review overhead. Timing will vary with network latency, model training time and review needs. Aggregate run time was 949.24 seconds versus 84.94 seconds. One additional pre-training block on wine led to a correction in ID detection.

[Read the protocol and limitations](benchmarks/efficiency/README.md) · [Inspect all decisions](benchmarks/efficiency/results.json) · [Verify offline](benchmarks/efficiency/verify.py)

</details>

## Explore the research

[v1.0 decision](#is-the-agent-ready-for-use) · [Adaptive search](#can-memory-choose-better-experiments) · [Scientific memory](#does-scientific-memory-help) · [Uncertainty](#does-uncertainty-aware-selection-help) · [Planning](#does-planning-improve-reflection) · [Reflection](#does-reflection-help) · [Install the skill](#install) · [Safeguards](#hook-and-runtime-checks)

The following sections cover the [general controller](lib/mlpipeline_agent.py), its research strategies and historical results. Its scientist and independent reviewer run at every step. The CSV command uses bounded Python operations between AI gate reviews.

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

## Is the agent ready for use?

**Use planned validation in the general controller.** v1.0.0 adds an opt-in `calibrated` strategy for tabular regression. It estimates the benefit of a proposed fourth experiment and requires historical evidence plus a second opinion before replacing the reviewed choice.

On five new datasets, calibrated search increased average test error by **1.40%** versus planned validation. It tied 12 times and lost three times. All three losses came from a single task. The release closes this research cycle with the conservative strategy still experimental.

[Download the interactive decision report](benchmarks/calibrated/explore.html) · [Read the benchmark](benchmarks/calibrated/README.md) · [Get all 120 scores](benchmarks/calibrated/scores.csv) · [Verify the evidence](benchmarks/calibrated/verify.py)

Open the downloaded HTML locally, choose a task and seed, and compare both hypotheses. The report shows predicted and observed validation gains separately from final test error.

| Held-out MAE ↓ | Planned | v0.9 adaptive | v1.0 calibrated |
| --- | ---: | ---: | ---: |
| Penguin mass · g | **239.01** | 263.60 | 255.79 |
| Restaurant tip · USD | 0.860 | 0.860 | 0.860 |
| Geyser waiting time · min | **4.431** | 4.448 | **4.431** |
| Monthly air passengers · thousands | 26.196 | 26.196 | 26.196 |
| Taxi duration · min | 6.138 | **6.105** | 6.138 |

<details>
<summary><strong>Why did v1.0 keep all 15 planned fourth trials?</strong></summary>

Six pairs of proposals agreed. Four comparisons had fewer than five independent historical pairs. Five had insufficient evidence of an advantage. With no replacements, this study provides no positive evidence for the ability to choose a better alternative.

Allowing the baselines to compete changed three winners. Ridge narrowly won the penguin validation comparisons but had 7.02% higher error on unseen measurement groups. Baseline eligibility alone reproduced every v1.0 winner.

The agent predicted a mean 10.90% validation gain from trial four and observed 0.71%. This is a warning about overly optimistic forecasts. The agent records each forecast error so future independent studies can adjust their estimates.

</details>

<details>
<summary><strong>Run with AI gates and review the results</strong></summary>

Follow the [environment setup](#start-an-autonomous-study). The recommended explicit invocation uses the planned strategy. Existing CLI defaults are preserved.

```bash
python3 lib/mlpipeline_agent.py --project /path/to/study run \
  --mode autonomous --strategy planned --experiments 4 \
  --objective "Use orders.csv to predict delivery hours from checkout fields. Hold out later dates and minimize MAE."
```

To test the experimental confidence rule, use `--strategy calibrated --dataset-id orders-v1 --memory "$HOME/.ml-pipeline/studies.sqlite"` in place of `--strategy planned`. Reuse the same ID across copies and splits. Keep the SQLite archive private. The controller records the selected experiment and its validation forecast error only after the final audit. Inspect `ml_pipeline/REPORT.md` for the comparison and `ml_pipeline/PIPELINE.md` for the evidence behind each gate.

</details>

## Can memory choose better experiments?

**v0.9.0 adds an opt-in adaptive search for tabular regression with MAE.** The agent can use earlier studies to reserve a missing model family, use validation errors to choose the fourth trial and allow either reference model to win. Before training, a separate AI review asks which mistakes the average error could hide.

**Use planned validation for now.** On five new datasets, adaptive search increased mean test MAE by **3.47%** versus planned validation. It recorded **0 wins, 6 ties and 9 losses** in 15 paired runs. Removing any single dataset still left an increase of 2.36% to 4.34%. The adaptive strategy remains opt-in.

[Explore all 15 paired runs](benchmarks/adaptive/explore.html) · [Compare all ten policies](benchmarks/adaptive/README.md) · [Download scores](benchmarks/adaptive/scores.csv) · [Check the calculations](benchmarks/adaptive/verify.py)

Download the HTML file and open it locally. Pick a task, seed and comparison policy. Amber highlights the trials that changed. Read the objective review, inspect the validation errors and omit one dataset to see how much it affected the overall result.

| Test MAE ↓ | Planned | Family | Correction | Baselines | Adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diamonds · USD | **496.08** | 515.86 | **496.08** | **496.08** | 515.86 |
| Garment · ratio | **0.1041** | **0.1041** | 0.1123 | **0.1041** | 0.1123 |
| News · shares | **2,159.71** | **2,159.71** | 2,191.72 | **2,159.71** | 2,191.72 |
| Posts · reach | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 | 8,282.25 |
| NOx · mg/m³ | **13.07** | **13.07** | 13.59 | **13.07** | 13.59 |
| Mean error change | Reference | +0.80% | +2.67% | 0.00% | +3.47% |

Each row reports held-out MAE averaged over three runs. Lower is better. Family, correction and baselines each change one part of planned validation. Adaptive combines the three. The same 16 historical studies were available for every new task.

<details>
<summary><strong>What did the agent learn?</strong></summary>

- **Memory crowded out a useful model.** In the first diamond run the agent reserved a forest, removing quadratic ridge. That increased held-out MAE by $59.36 in this run. The second reservation kept quadratic ridge, and the winner stayed the same.
- **The correction rule replaced a valuable trial.** In eight runs the ordinary fourth choice was absolute-error boosting (B2) and won. The correction rule tried a different model each time. It gave up all eight wins, accounting for 2.67 percentage points of the 3.47% overall increase.
- **The objective review exposed a tradeoff.** For the highest-share quarter of news articles, mean underprediction fell from 6,630 to 6,080 shares. For the lowest quarter, mean overprediction rose from 727 to 1,039. Overall MAE increased 1.48%. These are descriptive slice results. The agent kept the original metric.
- **Neither baseline displaced a winner.** Competing with the training mean and scaled ridge cost no additional trial slots. Their eligibility had zero effect on test error here.

</details>

<details>
<summary><strong>Run v0.9 with AI handling all four gates</strong></summary>

Start in a fresh project with the [required environment](#start-an-autonomous-study). Keep a stable dataset identifier across different splits of the same data.

```bash
python3 lib/mlpipeline_agent.py --project /path/to/study run \
  --mode autonomous --strategy adaptive --experiments 4 \
  --dataset-id orders-v1 --memory "$HOME/.ml-pipeline/studies.sqlite" \
  --objective "Predict delivery time in hours from fields known at checkout in orders.csv. Evaluate on later dates and minimize MAE."
```

The first three trials investigate distinct families. The fourth addresses a measured error pattern. With at least five slots, `--challenger` can independently challenge a further experiment. Use `--selection uncertainty` to rank candidates and baselines on the same validation and fold evidence. These options are independent of the default validation rule.

The agent saves the reviewed objective, experiments, unsuccessful ideas, competing baselines and verified final score after Gate D. Keep the database private. New studies read aggregate validation evidence. The final score stays out of the ranking and proposal rules.

</details>

## Does scientific memory help?

**v0.8.0 lets the agent learn from past studies.** Before the first fit, it takes a snapshot of completed studies. It gives more weight to datasets with similar training sizes, input counts and split types. A history of lower validation error can move a model ahead in a close decision. The final test stays sealed until selection is complete.

**Keep planned validation as the starting point.** Adding memory changed zero of 12 selections and reduced test error by **0.00%** on four fresh UCI tasks. All 12 comparisons tied. The uncertainty option lowered error by 1.58% and uncertainty with the challenger by 3.13% versus planned validation. The fixed plan led by 5.62%. Those percentages average relative changes across four datasets, with equal weight per dataset. The advantage of the fixed plan came from one task and reversed when air quality was left out.

[Download the interactive explorer](benchmarks/meta/explore.html) · [Study design and all eight policies](benchmarks/meta/README.md) · [CSV](benchmarks/meta/scores.csv) · [Verify the results](benchmarks/meta/verify.py)

Open the downloaded HTML in a browser. Choose a task and seed, inspect the AI's hypotheses and move the memory slider. Zero reproduces ordinary validation. The recorded 25% setting reproduces v0.8. The slider never changes the measured test scores.

| Mean test MAE ↓ | Fixed | Execution | Reflection | Planned | Uncertainty | Meta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Power · MW | 2.8788 | 2.8413 | 2.8413 | **2.8258** | **2.8258** | **2.8258** |
| Final grade · points | **0.8873** | **0.8873** | **0.8873** | **0.8873** | **0.8873** | **0.8873** |
| CO · mg/m³ | **0.3839** | 0.5076 | 0.5076 | 0.5076 | 0.4755 | 0.5076 |
| Appliances · Wh | **59.0761** | **59.0761** | **59.0761** | **59.0761** | **59.0761** | **59.0761** |

<details>
<summary><strong>What did the AI discover?</strong></summary>

- **Air quality exposed a gap in the search.** The fixed plan proposed fully grown randomized trees to capture sensor interactions. That candidate won all three fixed runs. Its mean test error was 0.3839 mg/m³ versus 0.5076 for planned validation and meta, a 24.37% reduction. The planned search never tried that forest. A ranking rule can only choose from the candidates it sees.
- **Household electricity revealed a tradeoff.** In run 17 the forest reduced average underprediction in the highest-use validation quartile from 123.19 to 71.89 Wh. Overall error rose from 49.08 to 53.57 Wh. The agent kept the kernel model under the agreed objective. A future peak-demand study would need to define that cost up front.
- **The simplest air-quality model deserved a place in the search.** Scaled ridge achieved 0.5040 mg/m³ on validation, narrowly ahead of the best planned candidate at 0.5066. Ridge was a reference only, so its test performance is unknown.
- **The power task shows the limit of family-level memory.** Two forests were the leading validation candidates in each run. Both received the same adjustment, so memory could never distinguish them.

</details>

<details>
<summary><strong>Run a study with scientific memory and AI gates</strong></summary>

Use a fresh project and a stable dataset ID. Keep the same ID across copies or splits of the same data. The [setup instructions](#start-an-autonomous-study) describe the Python environment and Codex login.

```bash
python3 lib/mlpipeline_agent.py --project /path/to/study run \
  --mode autonomous --strategy meta --experiments 4 \
  --dataset-id orders-v1 --memory "$HOME/.ml-pipeline/studies.sqlite" \
  --objective "Predict delivery time in hours from information available at checkout in orders.csv. Evaluate on later dates and minimize MAE."
```

AI reviews all four gates. The controller checks evidence and can stop on failed verification. The optional `--challenger` invites a blind alternative. The optional `--selection uncertainty` changes the local ranking rule. Neither is required for meta-learning.

The local archive stores hypotheses, unsuccessful trials, validation outcomes, the selected model and its final test metric after Gate D. Keep the archive private. The transfer rule uses historical validation errors only. It needs three independent sources for a family comparison and supports minimized MAE. Without enough evidence the adjustment is zero. See [the memory implementation](lib/mlpipeline_memory.py) and [12 built-in studies](lib/mlpipeline_meta_seed.json).

</details>

## Does uncertainty-aware selection help?

**The controller can check whether a candidate performs consistently across three training folds.** Enable it with `--selection uncertainty`. The separate `--challenger` flag invites an independent alternative when the reviewer requests an eligible follow-up experiment. Both options work with autonomous gates.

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

The advanced research controller below uses Codex. Both host adapters apply to the CSV workflow above.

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

## Other installation methods

For a CSV study, use the [plugin installer](#install). The following standalone setup is for manual skill use.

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
approved the gate. The hook also reads the local scripts and notebooks a command runs.

Only you can approve a gate. A second hook records your own reply, such as "approve gate B" or a
"yes" to "Do you approve Gate B?", in `ml_pipeline/.approvals.json`. The whole reply has to be an
approval. If it also asks for something or sets a condition, nothing is recorded and the agent asks
again. A gate line the agent writes without that record is denied. To skip ahead, reply "override gate B". An override needs your
agreement and none of the gate's figures or records. Gates that a study recorded
with v1.3.0 or earlier keep counting. Set `ML_PIPELINE_REQUIRE_USER_APPROVAL=0` to accept the ledger alone.

Outside a pipeline project the hook looks for a second sign of machine learning before it denies a
call, and it ignores commands that only read, print or commit text. A `PostToolUse` hook warns when a metric looks too good to be honest or a split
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

The code is [Apache-2.0](LICENSE). The two [UCI examples](benchmarks/hosts/#data-credits) are distributed under CC BY 4.0.
