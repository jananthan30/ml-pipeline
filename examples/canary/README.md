# Canary dataset

`canary.csv` — 2,000 rows, features `x0..x4`, binary target `y`.
`y = 1[x0 + x1·x2 − 0.5·x3 > 0]` with **20% of labels flipped at random** (x4 is pure noise).

With independent label noise, even a perfect prediction of the original label has expected accuracy of 0.80. A finite sample can score higher by chance. On a 400-row test, the three-standard-error threshold is 0.86. Scores above it warrant a check for duplicates, target-derived inputs and accidental test reuse.

This check is for **accuracy only**. The [quick start](../../README.md#run-a-sample-locally) reports average precision for this binary task. Read the [sample report](https://jananthan30.github.io/ml-pipeline/sample.html) to see how it is interpreted.

Check a result: `python3 -c "import sys; sys.path.insert(0,'lib'); import mlpipeline_canary as c; print(c.verdict(0.91, 400))"`
Regenerate: `python3 examples/canary/make_canary.py`
