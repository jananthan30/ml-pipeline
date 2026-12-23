# v0.9.0 preregistered comparison

Five previously unseen tasks. The user delegated every gate to AI. Three paired repetitions (17, 42, 91) share a split (seed 42) within each task. Inspect structure and training outcomes only. Minimize MAE in the original units. Each objective audit identifies a quartile to check. Keep the primary objective unchanged. Learn the transfer prior from the same 16 historical tasks for all comparisons. No new study can update this snapshot.

- Diamond prices use 1,600 random rows from ggplot2 with matching carat, cut, color and clarity grouped. Treat zero dimensions as missing.
- Garment productivity uses planned inputs including the assigned daily target. Exclude outcomes, WIP, overtime, idle counts and incentives. Split by date.
- News shares use 1,600 random articles ordered by publication distance to extraction, holding publication days together. Exclude URL, collection age, shares on linked pages and historical keyword statistics. Predict observed shares at extraction rather than a fixed horizon.
- Posts use publication metadata and whole months, excluding page likes and all response information. The year on the month index is only a placeholder.
- Turbine NOx uses every 24th recorded hourly row in source order across all five years. Exclude CO. Predict from concurrent operating conditions. No assumed regular spacing.

All arms see training mean and ridge as references. Four distinct trial slots per search, shared fits and preprocessing, same B0 opening. Fixed uses precommitted candidates. Planned reserves distinct families before scoring and has an independently reviewed fourth choice. v0.7 uncertainty and v0.8 historical ranking use the same planned candidates. The primary comparison is full v0.9 versus planned validation. Isolate each new decision against planned validation.

1. Family only. If the best historically improving alternative family with at least three sources is absent from the initial three, replace slot three before any candidate scores. Use F1 for forest, K2 for kernel, P2 for quadratic. Refresh the fourth proposal using the changed history only.
2. Correction only. For the best validation candidate after three trials, if training MAE is under 60% of validation MAE test smoothing (K2, P2, F2, B3). Otherwise when the audited quartile has absolute signed bias greater than validation MAE test local interactions (F1, F3, B1). Otherwise test absolute error boosting (B2). Take first unused code with unused B2, F2, K2 and P2 as fallback.
3. Baselines only. Allow both training mean and ridge to win on validation, favoring simpler models on exact ties. Every arm already computes them.
4. Full adaptive combines 1–3. Memory controls exploration. All adaptive arms retain by local validation alone. No extra tests, challenger or additional trials. No test-driven changes.

Freeze selections and diagnostics for all tasks before opening any test set. One simultaneous test per task. Report equal-task mean of percent reduction in test MAE relative to planned after averaging seeds within task, per-task results, counts and leave-one-task-out sensitivity. Paired percentile intervals over groups or moving blocks of seven observed ordered units, shortened to half the test units when necessary, 2,000 resamples, seed 42. Very small time holdouts are descriptive. No deployment.
