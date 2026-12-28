# Plugin field tests

Two real tabular tasks, the same CSV bytes for both hosts and one fixed fast-mode protocol. The four AI checkpoints were delegated in advance. The worker ran locally on macOS with Python 3.11.15, seed 17 and three candidate families. The metric and partition rules were fixed before training.

| Host and trace | Rows | Training / validation / test | Best validation | Held-out | Study time |
|---|---:|---|---|---|---:|
| [Codex · Seeds](codex-seeds-study.json) | 210 | 126 / 42 / 42 | Logistic regression · 0.9771 macro F1 | 0.9344 macro F1 | 35.1 s |
| [Codex · Computer Hardware](codex-cpu-verified.json) | 209 | 125 / 42 / 42 | Extra Trees · 36.83 MAE | 27.51 MAE | 35.0 s |
| [Claude Code · Seeds](claude-seeds-study.json) | 210 | Stopped at A | No training | Unused | 4.0 s |
| [Claude Code · Computer Hardware](claude-cpu-study.json) | 209 | Stopped at A | No training | Unused | 3.4 s |

Macro F1 weights each variety equally and higher is better. MAE is mean absolute error in relative CPU performance units and lower is better. Timings cover the study, including reviews. They exclude installation, interpreter and dependency startup, sign-in checks and initial prompt translation. Each completed study generated four marimo notebooks, a ledger, figures, a model and one final-test receipt. The JSON extracts include decisions and receipt fingerprints and omit local paths, usage metadata and binary models.

The Claude rows above record v1.3.0, when the provider rejected model access.

## Claude Code in v1.4.0

Claude Code 2.1.358 completed both studies with the same data, seed, mode and candidates. Each used four live reviews and one held-out evaluation.

| Host and trace | Best validation | Held-out | Study time |
|---|---|---|---:|
| [Claude Code · Seeds](claude-seeds-v1.4.0.json) | Logistic regression · 0.9771 macro F1 | 0.9344 macro F1 | 68.5 s |
| [Claude Code · Computer Hardware](claude-cpu-v1.4.0.json) | Extra Trees · 36.83 MAE | 27.51 MAE | 66.7 s |

The held-out scores and test fingerprints match the Codex runs, because the models and splits are computed locally. The two studies ran at the same time as the test suite, so do not compare their times with the table above.

## What changed after a block

The [first CPU attempt](codex-cpu-study.json) stopped at Gate B. Identical non-target inputs were already assigned together, but the evidence said only `group` with no named entity key. The guard now explicitly verifies disjoint predictor rows after normalization for implicit groups and reports their grouping rule and overlap count. Training and the final test had not started. A fresh study used the same data, split seed, model menu and metric. The corrected audit recorded zero overlapping groups. The successful run took 35.0 seconds in addition to the initial 18.7-second stop.

The CPU model underestimated the upper quarter of validation outcomes by 57.83 units on average. Investigate performance on high-end machines with new observations before relying on those predictions. On Seeds the simplest candidate won. These small single-split studies test the workflow. They do not measure a performance uplift over v1.2, establish a provider ranking or isolate a causal benefit from AI reflection.

## How we tested the hosts

The installer registered a local release candidate in separate clean profiles for Codex CLI 0.177.4 and Claude Code 2.1.334. We used the installed launchers with the matching authenticated CLI. A read-only Codex call translated the Seeds prompt with the installed skill instructions into a structured argument list. The harness checked the exact list and passed it to the launcher without shell evaluation. The [film](https://jananthan30.github.io/ml-pipeline/watch.html) presents the request and returned command as title cards followed by captures of the live HTML report with pauses shortened. The CPU request and both Claude requests used `ask` directly. This exercises the plugin executables and native reviews, with chat UI discovery outside the test.

Claude Code authenticated, but the provider rejected model access. Both trials stopped after inspection, exploration and contract definition. There was no fallback, performance score or completed Claude audit. Mocked protocol tests cover structured success and rejection paths separately.

## Reproduce the studies

From a tagged checkout with Git, uv and your chosen CLI installed and signed in, choose a new output directory for each study. Set `host=claude` for Claude Code. Each successful run makes four live review requests.

```sh
host=codex
./ml-pipeline doctor --host "$host"
./ml-pipeline run docs/examples/seeds.csv --target variety --mode fast --host "$host" --output "$host-seeds-study"
./ml-pipeline ask "Predict performance from docs/examples/cpu.csv" --mode fast --host "$host" --output "$host-cpu-study"
```

Read the report from `<output>/ml_pipeline/index.html`. New reviews can differ. A replay of a published split provides a reproducibility check. Use a fresh cohort for future model improvements.

## Data credits

Both adapted CSVs are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The per-run JSON records the SHA-256 of each input.

- [Seeds](https://archive.ics.uci.edu/dataset/236/seeds), M. Charytanowicz, J. Niewczas, P. Kulczycki, P. A. Kowalski, S. Łukasik and S. Zak (2010), UCI Machine Learning Repository, [DOI](https://doi.org/10.24432/C5H30K). The [sample](../../docs/examples/seeds.csv) adds headers and converts whitespace to commas. All seven measurements and the three-class target are unchanged.
- [Computer Hardware](https://archive.ics.uci.edu/dataset/29/computer%2Bhardware), J. Feldmesser (1987), UCI Machine Learning Repository, [DOI](https://doi.org/10.24432/C5830D). The [sample](../../docs/examples/cpu.csv) adds headers and excludes vendor, model ID and the published estimated performance field. Six hardware features predict published relative performance.
