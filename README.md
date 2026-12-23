# ml-pipeline

A 16-step ML workflow with a scientist, an independent reviewer and executable checks.
Use the skill with manual gates by default, or explicitly start a managed study with Codex CLI.

## Start an autonomous study

Use a dedicated project directory with a dataset you are authorized to process. The controller runs
on macOS or Linux with Python 3.10+ and an authenticated Codex CLI supporting `exec --output-schema`.
Prepare the project's Python environment first, including marimo, matplotlib, pandas, numpy and
the modeling libraries you need. From a checkout of this repository, run

```bash
python3 lib/mlpipeline_agent.py --project /path/to/study run \
  --mode autonomous \
  --objective "Use events.csv to predict next-week cancellations for unseen accounts. Use only signup-time features. Maximize average precision."
```

The objective should name the data, outcome, population and prediction time. A new run uses an
empty or absent `ml_pipeline/` in the project. Each step invokes a workspace-writing scientist and
a fresh read-only reviewer. A clean 16-step pass uses **32 Codex calls**. Usage and charges follow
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
retains the best reviewed validation score for the current preparation, preferring the earlier
candidate on ties. It compares only the contracted metric in the specified direction.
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

The controller tests use scripted responses and fixture scores. They verify decisions, recovery and
guard behavior without using an AI subscription or measuring predictive performance.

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
→ baseline → candidates → what was ruled out and why → metric). And five provably wrong applications
are denied outright from the profile: a neural net on a small table, a random split on temporal
data, a non-group split on grouped data, accuracy as the selection metric on an imbalanced target,
and resampling before the split.

Prove it on the **canary**: `examples/canary/canary.csv` has an expected honest ceiling of 0.80
accuracy. Use `mlpipeline_canary.verdict` to account for finite test sizes. `ML_PIPELINE_ENFORCE=0` switches enforcement off for non-ML
projects. Codex and Kimi get the same rules as instructions (no hook support there).

## License

Apache-2.0
