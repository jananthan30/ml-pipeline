# Four AI reviews per CSV study

Across three paired studies the median speedup was **10.86×**. We verified identical input hashes, partitions, validation results, serialized winning models and test scores for all three pairs.

| Dataset | v1.0 | v1.1 | Speedup | Same held-out result in both arms |
|---|---:|---:|---:|---|
| Wine cultivars | 311.10 s | 26.13 s | 11.91× | Macro F1 of 1.000 on 36 wines |
| Iris species | 311.73 s | 28.76 s | 10.84× | Macro F1 of 0.9666 on 30 flowers |
| New York ozone | 326.40 s | 30.06 s | 10.86× | Mean absolute error of 8.04 ppb on 23 later dates |

| Sum across completed studies | v1.0 | v1.1 |
|---|---:|---:|
| Elapsed seconds | 949.235 | 84.944 |
| Live Codex calls | 135 | 12 |
| Reported input tokens, including cached input | 2,435,962 | 216,276 |
| Cached input tokens | 518,656 | 44,928 |
| Output tokens | 6,232 | 554 |
| Manual gate approvals | 0 | 0 |

The three v1.1 runs took **91.05% less combined study time** and made **91.11% fewer AI calls**. A separate blocked attempt took 31.433 seconds and five calls before the wine contract was corrected.

## What the comparison measures

This is a test of **review overhead** on three small tabular datasets. The original [v1.0 controller](https://github.com/jananthan30/ml-pipeline/blob/75e8876732c1f8ce35ae2ed3bce68f67c82f5503/lib/mlpipeline_agent.py) runs from a separate Git archive. Both arms use the same bounded Python worker, aggregate-evidence prompts, local verification, three model slots, seed 17, class and time rules, and one final evaluation per independent study. The v1.0 adapter gives the AI the outputs of each local operation to interpret and independently review. It also asks the planner to audit a fixed plan. The general agent’s open-ended code generation and unrestricted search are outside this test.

- v1.0 makes 22 scientist calls and 22 reviewer calls, including two additional training, tuning and validation cycles, plus one planner call.
- v1.1 keeps the 16 steps, runs routine operations and checks locally, and requests AI decisions at A, B, C and D. No extra experiment was enabled. This deliberately removes intermediate AI interpretation. Use the general agent if you need open-ended experimentation or step-by-step critique.
- Each final model is frozen after error analysis. The input hash, partition fingerprints, ordered validation results, retained model hash, final receipt and number of test touches are checked pairwise. The final scores did not affect any model choice.
- Stopwatch time starts immediately inside the study function. It includes input reading, fitting, AI waiting time, audit evidence, figures, reports and local gate checkpoint commits. It excludes installation, interpreter imports and the final report write. No human approvals were supplied. Different datasets ran concurrently. Each pair ran sequentially, v1.1 first on Iris and v1.0 first on the other two.

One run per arm gives a useful measurement of this setup. Latency, provider caching and the share of time spent training can all change the ratio. The call reduction follows from the review schedule. Equal scores are expected with fixed model selection. There is no direct estimate here of dollar savings, model quality gains or the impact of skipping intermediate AI checks on novel problems.

## Data and decisions

| Data | Contract | Split |
|---|---|---|
| [Wine](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) | Predict cultivar from chemical measurements | Stratified, 178 rows |
| [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) | Predict species from flower measurements | Stratified, one duplicate removed from 150 rows |
| [New York air quality](https://vincentarelbundock.github.io/Rdatasets/doc/datasets/airquality.html) | Estimate observed daily ozone from same-day weather in 1973 | Chronological, 116 of 153 rows with labels |

An early wine attempt was blocked before the split. The worker had mistaken a measurement named `malic_acid` for an entity identifier. The AI flagged the unsupported grouping. We narrowed ID detection, added a regression test, and ran both wine arms with the corrected rule. The incomplete attempt is reported separately in `results.json`. No test data was accessed in that attempt.

The conservative screen also removed Iris petal width because of a high correlation with the encoded label. It is a genuine measurement. Check the exclusions on your own task. On the ozone study, the selected model underestimated the highest quarter of **validation** readings by 13.4 ppb on average. The mean test error alone hides that pattern.

## Audit and reproduce

```bash
python3 benchmarks/efficiency/verify.py
```

This audits the aggregate [records and AI decisions](results.json) with the Python standard library. Reproduction below makes live Codex calls and requires a signed-in CLI, the repository history, Git author configuration and a suitable Python environment. Use a new directory. These are recorded public benchmarks. A new reproduction on the same public partitions is not fresh evidence for tuning.

```bash
work=$(mktemp -d)
python benchmarks/efficiency/prepare.py "$work"
for dataset in wine iris ozone; do
  for arm in v10 v11; do
    python benchmarks/efficiency/paired.py "$arm" "$dataset" "$work" || exit 1
  done
done
python benchmarks/efficiency/verify.py --export "$work"
```

The export writes `results.json` in this checkout. The commands above run in series to simplify inspection. Recorded environment used Python 3.11.15, scikit-learn 1.6.1, pandas 2.2.3, NumPy 1.26.4, SciPy 1.17.1, matplotlib 3.11.2, marimo 0.26.1, joblib 1.6.0 and Codex CLI 0.177.4 with low reasoning effort. Each model runs on one CPU thread. Codex chose its default model. Token counts come from the CLI’s turn usage records and include prompt overhead.
