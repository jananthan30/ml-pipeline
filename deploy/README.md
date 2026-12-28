# Run a reviewed model locally

Use a trusted, complete CSV study from v1.2.0. Gate D signs off on the evidence for the study. Starting a service is a separate operator action. Load only your own artifacts. Python model files can execute code when loaded. Keep the entire study directory read-only and pin the model digest independently in your deployment configuration.

## Check a batch

```bash
study=orders-study/ml_pipeline
cat "$study/inference.json"
ml-pipeline monitor "$study" next.csv --history events.jsonl
```

Use exactly the input columns in `inference.json`, with an optional fully labeled target. The checker verifies the four gates, model and evidence digests, frozen contract and one-use receipt before deserializing. A successful check prints an aggregate JSON event. Exit 2 signals an alert on a valid batch or invalid CLI syntax. Require a valid JSON event downstream. Missing values are handled by the fitted pipeline.

The reference is the training distribution. The checker flags an absolute missing-rate change above 10 percentage points, a numeric mean shift over half a training standard deviation, or more than 5% unfamiliar non-null categorical values. Small batches vary by chance. The mean limit widens to four standard errors, so a single row alerts only when it lies four standard deviations from the training mean. A missing-rate change must also be less likely than 1 in 1,000 under the training rate, so one missing value alerts in a column that was always filled. The same checks apply to outputs. With labels it flags degradation above 10% relative to validation on the contracted metric. The difference must also exceed three standard errors, counting the luck of the draw in both the batch and the validation rows. Binary batches need both classes to measure average precision. These are initial operational thresholds. Small batches can only reveal large shifts. Aggregate representative windows and confirm alerts across two labeled batches before investigating retraining with a fresh holdout.

## Serve privately

Have a secret manager inject `ML_PIPELINE_TOKEN`. For an interactive local trial, paste a random ASCII token of at least 24 characters at the silent read below, then press Enter.

```bash
read -rs ML_PIPELINE_TOKEN
export ML_PIPELINE_TOKEN
ml-pipeline serve orders-study/ml_pipeline
```

The adapter listens on loopback port 8080. Use `GET /health` for readiness. Send a JSON array of up to 1,000 records and at most one MiB to `POST /predict`. Include all input fields and omit the target. For a study whose only input is `distance`, a request from a client with the same secret looks like this.

```bash
curl -fsS http://127.0.0.1:8080/predict \
  -H "Authorization: Bearer $ML_PIPELINE_TOKEN" -H 'Content-Type: application/json' \
  --data '[{"distance":14.2}]'
```

Binary predictions are probabilities of the positive class in `inference.json`. Multiclass outputs are labels. Regression outputs retain the original units. The service emits aggregate JSON events on stdout without request rows. Collect those with your logging infrastructure. Use the batch checker when outcomes arrive.

## Container handoff and rollback

Build from the repository root. The image uses Python 3.11, the benchmark package constraints and a non-root account. Match training and runtime versions. Set `ML_MODEL_SHA256` from a trusted release record outside the study. Keep tokens in a secret store and ensure UID 10001 can read the mounted directory.

```bash
docker build -f deploy/Dockerfile -t ml-pipeline:1.2.0 .
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1:8080:8080 -e ML_PIPELINE_TOKEN -e ML_MODEL_SHA256 \
  -v "$PWD/orders-study/ml_pipeline:/study:ro" ml-pipeline:1.2.0
```

Use the bundled single-process HTTP adapter behind an authenticated TLS gateway on a private network. Restrict ingress and egress, rotate secrets, enforce request deadlines and rate limits, and run your own load and failure tests. Before shifting traffic, compare representative responses with the approved local model. Keep the prior image, exact model digest and study mounted as a separate revision. Route traffic back if readiness, latency or quality checks fail. Never automatically retrain on production feedback or a previous test set.

This handoff does not establish an SLA, compliance status or tenant isolation. Identity integration, policy enforcement, audit retention and production infrastructure remain operator responsibilities.
