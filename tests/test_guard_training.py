"""Behavioural tests for hooks/guard_training.py.

Run:  python3 -m unittest tests/test_guard_training.py
The hook is exercised end to end through main(), with stdin/stdout swapped in-process.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))
import guard_training as hook  # noqa: E402

GATE_A = "# Pipeline\n- Gate A: approved 2026-09-16\n"
GATE_AB = GATE_A + "- Gate B: approved 2026-09-17\n"
OVERRIDE = GATE_A + "- Override: Gate B - user approved skipping to training 2026-09-17 - reason: deadline\n"
GATE_ABC = GATE_AB + "- Gate C: approved 2026-09-18\n"
OVERRIDE_C = GATE_AB + "- Override: Gate C - user approved evaluating on the test set 2026-09-18 - reason: demo\n"


@contextlib.contextmanager
def _stdin(text: str):
    old, sys.stdin = sys.stdin, io.StringIO(text)
    try:
        yield
    finally:
        sys.stdin = old


def grants(*texts):
    """An approvals file in which the user agreed to every gate and override the texts record."""
    text = "\n".join(str(t) for t in texts if t)
    return json.dumps({"version": 1, "gates": {g: {} for g in hook.approved_gates_in(text)},
                       "overrides": {o: {} for o in hook.overrides_in(text)}})


def age(path, days=30):
    """A ledger that was here before the plugin was updated."""
    then = path.stat().st_mtime - days * 86400
    os.utime(path, (then, then))


def run(tool_input, pipeline_md=None, tool="Bash", env=None, cwd_sub="", files=None, user_agreed=True):
    """Run the hook against a temp project. Returns (decision, reason).

    ``user_agreed`` stores the user's approval of every gate the ledger or the call records.
    """
    with tempfile.TemporaryDirectory() as tmp:
        if pipeline_md is not None:
            (Path(tmp) / "ml_pipeline").mkdir(exist_ok=True)
            (Path(tmp) / "ml_pipeline" / "PIPELINE.md").write_text(pipeline_md)
            age(Path(tmp) / "ml_pipeline" / "PIPELINE.md")
            if user_agreed:
                (Path(tmp) / "ml_pipeline" / hook.APPROVALS_FILE).write_text(grants(pipeline_md, *tool_input.values()))
        for rel, data in (files or {}).items():
            path = Path(tmp) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data if isinstance(data, bytes) else data.encode())
            age(path)
        cwd = Path(tmp) / cwd_sub
        cwd.mkdir(parents=True, exist_ok=True)
        if "file_path" in tool_input and str(tool_input["file_path"]).startswith("./"):
            tool_input = {**tool_input, "file_path": str(Path(tmp) / tool_input["file_path"][2:])}
        payload = json.dumps({"tool_name": tool, "tool_input": tool_input, "cwd": str(cwd)})
        saved = dict(os.environ)
        os.environ.pop("ML_PIPELINE_ENFORCE", None)
        os.environ.pop("ML_PIPELINE_FILE", None)
        os.environ.pop("ML_PIPELINE_REQUIRE_USER_APPROVAL", None)
        os.environ.update(env or {})
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), _stdin(payload):
                hook.main()
        finally:
            os.environ.clear()
            os.environ.update(saved)
    result = json.loads(out.getvalue() or "{}")
    specific = result.get("hookSpecificOutput", {})
    return specific.get("permissionDecision", "allow"), specific.get("permissionDecisionReason", "")


class NotMLAtAll(unittest.TestCase):
    def test_plain_command_allowed(self):
        self.assertEqual(run({"command": "ls -la && git status"})[0], "allow")

    def test_fit_only_in_comment_allowed(self):
        self.assertEqual(run({"command": "python -c '# model.fit(X_train, y_train)'"})[0], "allow")

    def test_markdown_edit_allowed(self):
        tool_input = {"file_path": "/x/README.md", "content": "call model.fit(X_train, y_train)"}
        self.assertEqual(run(tool_input, tool="Write")[0], "allow")

    def test_removing_a_fit_is_allowed(self):
        tool_input = {"file_path": "/x/train.py", "old_string": "clf.fit(X, y)", "new_string": "pass"}
        self.assertEqual(run(tool_input, tool="Edit")[0], "allow")

    def test_kill_switch(self):
        cmd = {"command": "python -c 'RandomForestClassifier().fit(X_train, y_train)'"}
        self.assertEqual(run(cmd, env={"ML_PIPELINE_ENFORCE": "0"})[0], "allow")


class NoPipelineFile(unittest.TestCase):
    def test_model_training_denied(self):
        decision, reason = run({"command": "clf = RandomForestClassifier()\nclf.fit(X_train, y_train)"})
        self.assertEqual(decision, "deny")
        self.assertIn("step 1", reason)

    def test_bare_model_fit_is_treated_as_training(self):
        self.assertEqual(run({"command": "model.fit(X_train, y_train)"})[0], "deny")

    def test_transformer_fit_allowed(self):
        self.assertEqual(run({"command": "StandardScaler().fit(X_train)"})[0], "allow")

    def test_torch_training_denied(self):
        self.assertEqual(run({"command": "loss.backward()\noptimizer.step()"})[0], "deny")

    def test_xgboost_denied(self):
        self.assertEqual(run({"command": "bst = xgb.train(params, dtrain, 100)"})[0], "deny")

    def test_write_tool_scans_content(self):
        tool_input = {"file_path": "/x/03_model.py", "content": "LogisticRegression().fit(X_train, y_train)"}
        self.assertEqual(run(tool_input, tool="Write")[0], "deny")


class BeforeGateA(unittest.TestCase):
    md = "# Pipeline\n- Gate A: todo\n"

    def test_transformer_fit_denied(self):
        decision, reason = run({"command": "scaler.fit(X_train)"}, self.md)
        self.assertEqual(decision, "deny")
        self.assertIn("Gate A", reason)

    def test_model_fit_denied(self):
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, self.md)[0], "deny")

    def test_negated_approval_does_not_count(self):
        md = "- Gate A: not yet approved\n- Gate B: awaiting approval\n"
        self.assertEqual(run({"command": "scaler.fit(X_train)"}, md)[0], "deny")


class AfterGateA(unittest.TestCase):
    def test_transformer_class_allowed(self):
        self.assertEqual(run({"command": "scaler = StandardScaler()\nscaler.fit(X_train)"}, GATE_A)[0], "allow")

    def test_transformer_variable_allowed(self):
        self.assertEqual(run({"command": "enc.fit(X_train[cat_cols])"}, GATE_A)[0], "allow")

    def test_column_transformer_allowed(self):
        cmd = "preprocessor = ColumnTransformer([('num', num_pipe, num_cols)])\npreprocessor.fit(X_train)"
        self.assertEqual(run({"command": cmd}, GATE_A)[0], "allow")

    def test_model_denied(self):
        decision, reason = run({"command": "LogisticRegression().fit(X_train, y_train)"}, GATE_A)
        self.assertEqual(decision, "deny")
        self.assertIn("Gate B", reason)

    def test_pipeline_containing_a_model_denied(self):
        cmd = "pipe = make_pipeline(StandardScaler(), LogisticRegression())\npipe.fit(X_train, y_train)"
        self.assertEqual(run({"command": cmd}, GATE_A)[0], "deny")


class AfterGateB(unittest.TestCase):
    def test_model_allowed(self):
        self.assertEqual(run({"command": "RandomForestClassifier().fit(X_train, y_train)"}, GATE_AB)[0], "allow")

    def test_override_unlocks_training(self):
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, OVERRIDE)[0], "allow")

    def test_fit_on_test_split_still_denied(self):
        decision, reason = run({"command": "clf.fit(X_test, y_test)"}, GATE_AB)
        self.assertEqual(decision, "deny")
        self.assertIn("test", reason)

    def test_fit_transform_on_test_denied(self):
        self.assertEqual(run({"command": "scaler.fit_transform(df_test)"}, GATE_AB)[0], "deny")

    def test_train_test_split_itself_is_fine(self):
        cmd = "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nclf.fit(X_train, y_train)"
        self.assertEqual(run({"command": cmd}, GATE_AB)[0], "allow")


class SelectionLeakage(unittest.TestCase):
    """Evaluating on the test split before Gate C is selection leakage — the kind that matters most."""

    def test_metric_on_test_before_gate_c_denied(self):
        decision, reason = run({"command": "print(accuracy_score(y_test, clf.predict(X_test)))"}, GATE_AB)
        self.assertEqual(decision, "deny")
        self.assertIn("Gate C", reason)

    def test_score_on_test_without_pipeline_denied(self):
        self.assertEqual(run({"command": "clf.score(X_test, y_test)"})[0], "deny")

    def test_metric_on_test_after_gate_c_allowed(self):
        self.assertEqual(run({"command": "accuracy_score(y_test, clf.predict(X_test))"}, GATE_ABC)[0], "allow")

    def test_override_c_allows(self):
        self.assertEqual(run({"command": "clf.score(X_test, y_test)"}, OVERRIDE_C)[0], "allow")

    def test_validation_evaluation_is_fine(self):
        self.assertEqual(run({"command": "roc_auc_score(y_val, clf.predict_proba(X_val)[:, 1])"}, GATE_AB)[0], "allow")

    def test_transforming_test_is_preprocessing_not_evaluation(self):
        self.assertEqual(run({"command": "X_test_s = scaler.transform(X_test)"}, GATE_A)[0], "allow")


PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 2000          # > 1,024 bytes, fine for the hook's size check
TINY = b"\x89PNG\r\n\x1a\n" + b"\0" * 50
LEDGER_A = ("- Figure 01_missingness.png: none missing.\n"
            "- Figure 02_target_balance.png: 51% vs 49%.\n"
            "- Figure 02_distributions.png: two skewed.\n")
ARTIFACTS_A = {"ml_pipeline/data_profile.json": "{}", "ml_pipeline/figures/01_missingness.png": PNG,
               "ml_pipeline/figures/02_target_balance.png": PNG, "ml_pipeline/figures/02_distributions.png": PNG}
RATIONALE = ("Model rationale:\n- traits: binary, 1,000 rows (small)\n- baseline: dummy + logistic\n"
             "- candidates: boosting\n- ruled out: neural nets (small data)\n- metric: PR-AUC\n")


def write_md(content):
    return {"file_path": "./ml_pipeline/PIPELINE.md", "content": content}


class GateRecording(unittest.TestCase):
    """A gate line is denied until that gate's artifacts exist on disk."""

    def test_gate_a_denied_without_anything(self):
        decision, reason = run(write_md("- Gate A: approved 2026-09-16\n"), pipeline_md="", tool="Write")
        self.assertEqual(decision, "deny")
        self.assertIn("data_profile.json missing", reason)
        self.assertIn("figures/01_*.png 0 found (need 1)", reason)

    def test_gate_a_allowed_when_complete(self):
        decision, _ = run(write_md(LEDGER_A + "- Gate A: approved 2026-09-16\n"), pipeline_md="", tool="Write", files=ARTIFACTS_A)
        self.assertEqual(decision, "allow")

    def test_png_without_ledger_line_denied(self):
        files = {**ARTIFACTS_A, "ml_pipeline/figures/02_extra.png": PNG}
        decision, reason = run(write_md(LEDGER_A + "- Gate A: approved 2026-09-16\n"), pipeline_md="", tool="Write", files=files)
        self.assertEqual(decision, "deny")
        self.assertIn("02_extra.png has no '- Figure 02_extra.png:' line", reason)

    def test_tiny_png_denied(self):
        files = {**ARTIFACTS_A, "ml_pipeline/figures/01_missingness.png": TINY}
        decision, reason = run(write_md(LEDGER_A + "- Gate A: approved 2026-09-16\n"), pipeline_md="", tool="Write", files=files)
        self.assertEqual(decision, "deny")
        self.assertIn("(empty?)", reason)

    def test_ledger_in_existing_file_counts(self):
        decision, _ = run(write_md("- Gate A: approved 2026-09-16\n"), pipeline_md=LEDGER_A, tool="Write", files=ARTIFACTS_A)
        self.assertEqual(decision, "allow")

    def test_bash_append_is_checked_too(self):
        cmd = {"command": "echo '- Gate A: approved 2026-09-16' >> ml_pipeline/PIPELINE.md"}
        self.assertEqual(run(cmd, pipeline_md="")[0], "deny")

    def test_negated_line_is_not_a_recording(self):
        self.assertEqual(run(write_md("- Gate A: not yet approved\n"), pipeline_md="", tool="Write")[0], "allow")

    def test_gate_b_needs_rationale_and_figure(self):
        files = {**ARTIFACTS_A, "ml_pipeline/figures/04_cleaning.png": PNG}
        ledger = LEDGER_A + "- Figure 04_cleaning.png: 312 rows dropped.\n"
        decision, reason = run(write_md(ledger + "- Gate B: approved 2026-09-17\n"), pipeline_md="", tool="Write", files=files)
        self.assertEqual(decision, "deny")
        self.assertIn("Model rationale block missing lines: traits, baseline, candidates, ruled out, metric", reason)
        partial = "Model rationale:\n- traits: x\n- baseline: y\n"
        decision, reason = run(write_md(ledger + partial + "- Gate B: approved 2026-09-17\n"), pipeline_md="", tool="Write", files=files)
        self.assertIn("missing lines: candidates, ruled out, metric", reason)
        decision, _ = run(write_md(ledger + RATIONALE + "- Gate B: approved 2026-09-17\n"), pipeline_md="", tool="Write", files=files)
        self.assertEqual(decision, "allow")

    def test_gate_c_and_d(self):
        files = {**ARTIFACTS_A, "ml_pipeline/figures/12_roc.png": PNG, "ml_pipeline/figures/13_errors.png": PNG}
        ledger = LEDGER_A + "- Figure 12_roc.png: AUC 0.8.\n- Figure 13_errors.png: worst slice.\n"
        self.assertEqual(run(write_md(ledger + "- Gate C: approved 2026-09-18\n"), pipeline_md="", tool="Write", files=files)[0], "allow")
        decision, reason = run(write_md(ledger + "- Gate D: approved 2026-09-19\n"), pipeline_md="", tool="Write", files=files)
        self.assertEqual(decision, "deny")
        self.assertIn("no '- Step 14 final test:' line", reason)
        ledger += "- Step 14 final test: acc=0.79 (touch 1, 2026-09-19)\n"
        self.assertEqual(run(write_md(ledger + "- Gate D: approved 2026-09-19\n"), pipeline_md="", tool="Write", files=files)[0], "allow")


def profile_with(**traits):
    base = {"n_rows": 1000, "n_features": 5, "task": "binary", "minority_frac": 0.4, "has_datetime": False,
            "has_groups": False, "small_data": True, "imbalanced": False, "high_card_categoricals": []}
    base.update(traits)
    return {"ml_pipeline/data_profile.json": json.dumps({"traits": base})}


class RedFlags(unittest.TestCase):
    """Provably wrong model applications are denied; each has an override line."""

    def test_neural_net_on_small_data(self):
        decision, reason = run({"command": "clf = MLPClassifier()\nclf.fit(X_train, y_train)"}, GATE_AB, files=profile_with(small_data=True))
        self.assertEqual(decision, "deny")
        self.assertIn("red flag neural-net-small-data", reason)

    def test_neural_net_without_training_call_is_fine(self):
        self.assertEqual(run({"command": "from sklearn.neural_network import MLPClassifier"}, GATE_AB, files=profile_with())[0], "allow")

    def test_random_split_on_temporal_data(self):
        decision, reason = run({"command": "train_test_split(X, y, test_size=0.2)"}, GATE_A, files=profile_with(has_datetime=True))
        self.assertEqual(decision, "deny")
        self.assertIn("red flag random-split-temporal", reason)
        self.assertEqual(run({"command": "TimeSeriesSplit(n_splits=5)"}, GATE_A, files=profile_with(has_datetime=True))[0], "allow")

    def test_group_split(self):
        decision, reason = run({"command": "KFold(n_splits=5)"}, GATE_A, files=profile_with(has_groups=True))
        self.assertEqual(decision, "deny")
        self.assertIn("red flag group-split", reason)
        self.assertEqual(run({"command": "GroupKFold(n_splits=5)"}, GATE_A, files=profile_with(has_groups=True))[0], "allow")

    def test_accuracy_selection_on_imbalanced(self):
        decision, reason = run({"command": "GridSearchCV(clf, grid, scoring='accuracy')"}, GATE_AB, files=profile_with(imbalanced=True, minority_frac=0.05))
        self.assertEqual(decision, "deny")
        self.assertIn("red flag accuracy-imbalanced", reason)
        self.assertEqual(run({"command": "GridSearchCV(clf, grid, scoring='average_precision')"}, GATE_AB, files=profile_with(imbalanced=True))[0], "allow")

    def test_resample_before_split(self):
        decision, reason = run({"command": "X_res, y_res = SMOTE().fit_resample(X, y)"}, GATE_AB, files=profile_with())
        self.assertEqual(decision, "deny")
        self.assertIn("red flag resample-before-split", reason)
        self.assertEqual(run({"command": "SMOTE().fit_resample(X_train, y_train)"}, GATE_AB, files=profile_with())[0], "allow")

    def test_override_lifts_one_flag(self):
        md = GATE_A + "- Override: red flag random-split-temporal - user approved a random split 2026-09-16 - reason: signup date only\n"
        self.assertEqual(run({"command": "train_test_split(X, y)"}, md, files=profile_with(has_datetime=True))[0], "allow")
        self.assertEqual(run({"command": "KFold(5)"}, md, files=profile_with(has_datetime=True, has_groups=True))[0], "deny")

    def test_no_profile_no_flags(self):
        self.assertEqual(run({"command": "train_test_split(X, y)"}, GATE_A)[0], "allow")


class PipelineDiscovery(unittest.TestCase):
    def test_found_from_a_subdirectory(self):
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, GATE_AB, cwd_sub="notebooks/sub")[0], "allow")
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, GATE_A, cwd_sub="notebooks/sub")[0], "deny")

    def test_naming_another_study_does_not_borrow_its_approvals(self):
        files = {"done/ml_pipeline/PIPELINE.md": GATE_AB, "done/ml_pipeline/03_model.py": "clf.fit(X_train, y_train)",
                 "fresh/ml_pipeline/PIPELINE.md": GATE_A, "fresh/train.py": "clf.fit(X_train, y_train)"}
        paused = {**files, "fresh/ml_pipeline/workflow.json": json.dumps(dict(step=6, mode="autonomous", status="waiting", gates={"A": {}}, frozen=None))}
        for command in ("python train.py --baseline ../done/ml_pipeline/metrics.json", "cp ../done/ml_pipeline/guard.py ml_pipeline/ && python train.py"):
            for state in (files, paused):
                with self.subTest(command=command, paused=state is paused):
                    self.assertEqual(run({"command": command}, cwd_sub="fresh", files=state)[0], "deny")
        above = (("python fresh/train.py --x done/ml_pipeline/y", "deny"), ("python done/ml_pipeline/03_model.py", "allow"),
                 ("python done/ml_pipeline/03_model.py && python fresh/train.py", "deny"), ("cd fresh && python train.py", "deny"))
        for command, decision in above:
            with self.subTest(command=command):
                self.assertEqual(run({"command": command}, files=files)[0], decision)

    def test_a_sibling_does_not_inherit_approvals(self):
        files = {"study/ml_pipeline/PIPELINE.md": GATE_ABC, "app/readme.txt": "x"}
        call = {"file_path": "./app/train.py", "content": "SVC().fit(X_train, y_train)\nm.score(X_test, y_test)"}
        self.assertEqual(run(call, tool="Write", files=files)[0], "deny")
        self.assertEqual(run({"command": "cd app && python -c 'SVC().fit(X_train, y_train)'"}, files=files)[0], "deny")

    def test_long_arguments_are_read_quickly(self):
        started = time.perf_counter()
        hook.study_worked_on({"command": "x" * 30_000 + " ml_pipeline/PIPELINE.md"}, "/")
        hook.pipeline_for({"command": "python " + "x" * 30_000 + " ml_pipeline/a.py"}, "/")
        hook.analyse("for tr, test_idx in cv.split(X):\n    m.score(X[test_idx])\n" * 1500)
        self.assertLess(time.perf_counter() - started, 2)

    def test_looking_for_studies_never_stalls(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(60):
                for j in range(60):
                    (Path(tmp) / f"d{i}" / f"e{j}").mkdir(parents=True)
            blocked = Path(tmp) / "a_blocked"
            blocked.mkdir()
            blocked.chmod(0)
            study = Path(tmp) / "a_app" / "ml_pipeline"
            study.mkdir(parents=True)
            (study / "PIPELINE.md").write_text("x")
            hook.studies_below.cache_clear()
            started = time.perf_counter()
            found = hook.studies_below(tmp)
            self.assertLess(time.perf_counter() - started, 1)
            blocked.chmod(0o755)
        self.assertEqual([p.parent.parent.name for p in found], ["a_app"])

    def test_a_session_opened_above_its_study(self):
        train, study = {"command": "clf.fit(X_train, y_train)"}, "app/ml_pipeline/PIPELINE.md"
        self.assertEqual(run(train, files={study: GATE_AB})[0], "allow")
        self.assertEqual(run(train, files={study: GATE_A})[0], "deny")
        two = {study: GATE_A, "other/ml_pipeline/PIPELINE.md": GATE_AB}
        self.assertIn("Gate B", run(train, files=two)[1])  # which study is meant is unclear, so all must be approved
        self.assertEqual(run(train, files={k: GATE_AB for k in two})[0], "allow")
        for command, decision in (("cd other && clf.fit(X_train, y_train)", "allow"), ("cd 'app'; clf.fit(X_train, y_train)", "deny")):
            self.assertEqual(run({"command": command}, files=two)[0], decision)
        for folder, decision in (("other", "allow"), ("app", "deny")):
            call = {"file_path": f"./{folder}/train.py", "content": "clf.fit(X_train, y_train)"}
            self.assertEqual(run(call, tool="Write", files=two)[0], decision)

    def test_env_var_points_at_pipeline_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elsewhere.md"
            path.write_text(GATE_AB)
            (Path(tmp) / hook.APPROVALS_FILE).write_text(grants(GATE_AB))
            decision, _ = run({"command": "clf.fit(X_train, y_train)"}, env={"ML_PIPELINE_FILE": str(path)})
        self.assertEqual(decision, "allow")


class ManagedWorkflow(unittest.TestCase):
    def test_markdown_does_not_authorize_training_or_test(self):
        path = "ml_pipeline/workflow.json"
        workflow = dict(step=6, mode="autonomous", status="running", gates={"A": {}}, frozen=None)
        self.assertEqual(run({"command": "model.fit(X_train, y_train)"}, GATE_ABC,
                             files={path: json.dumps(workflow)})[0], "deny")
        workflow.update(step=13, gates={"A": {}, "B": {}, "C": {}})
        self.assertEqual(run({"command": "model.predict(X_test)"}, GATE_ABC,
                             files={path: json.dumps(workflow)})[0], "deny")
        workflow.update(status="waiting")
        self.assertEqual(run({"command": "python3 agent.py resume --approve C"}, GATE_ABC,
                             files={path: json.dumps(workflow)})[0], "allow")

    def test_corrupt_workflow_fails_closed(self):
        decision, reason = run({"command": "model.fit(X_train, y_train)"}, GATE_ABC,
                               files={"ml_pipeline/workflow.json": "invalid json"})
        self.assertEqual(decision, "deny")
        self.assertIn("verifier error", reason)


NEW_AB = GATE_AB.replace("2026-09", "2027-09")  # recorded after approvals were kept
OVERRIDE_B_LINE = "- Override: Gate B - user approved training 2026-12-27 - reason: not enough time\n"
OVERRIDE_C_LINE = "- Override: Gate C - user approved evaluating on the test set 2026-12-27 - reason: demo\n"


class RecordingAnOverride(unittest.TestCase):
    """Issue 16. An override exists for when the gate's artifacts do not, so it never needs them."""

    def ways(self, line):
        yield "Write", write_md(GATE_A + line)
        yield "Edit", {"file_path": "./ml_pipeline/PIPELINE.md", "old_string": "# Pipeline\n", "new_string": "# Pipeline\n" + line}
        yield "Bash", {"command": f"echo '{line.strip()}' >> ml_pipeline/PIPELINE.md"}

    def test_the_line_from_the_denial_message_is_accepted(self):
        for line in (OVERRIDE_B_LINE, OVERRIDE_C_LINE):
            for tool, call in self.ways(line):
                with self.subTest(tool=tool, line=line):
                    self.assertEqual(run(call, pipeline_md=GATE_A, tool=tool), ("allow", ""))

    def test_agreeing_to_one_override_is_enough(self):
        """The words after the target describe it. They are not further overrides to agree to."""
        for what, tail in (("final test", "user approved a second evaluation on the test set"),
                           ("red flag group-split", "user approved training with a random split")):
            line = f"- Override: {what} - {tail} 2026-12-27 - reason: demo\n"
            for tool, call in self.ways(line):
                with self.subTest(tool=tool, what=what):
                    self.assertEqual(run(call, pipeline_md=GATE_A, tool=tool), ("allow", ""))

    def test_the_agent_cannot_grant_it(self):
        for tool, call in self.ways(OVERRIDE_B_LINE):
            decision, reason = run(call, pipeline_md=GATE_A, tool=tool, user_agreed=False)
            self.assertEqual(decision, "deny")
            self.assertIn("Do you want to override Gate B?" if tool != "Write" else "Do you want to override", reason)

    def test_a_reason_containing_a_negation_still_unlocks(self):
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, GATE_A + OVERRIDE_B_LINE)[0], "allow")
        refused = GATE_A + "- Override: Gate B - not agreed yet\n"
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, refused)[0], "deny")


class UserApproval(unittest.TestCase):
    """A gate line counts only when the user approved that gate."""

    def test_recording_needs_the_user(self):
        call = write_md(LEDGER_A + "- Gate A: approved 2026-09-16\n")
        decision, reason = run(call, pipeline_md="", tool="Write", files=ARTIFACTS_A, user_agreed=False)
        self.assertEqual(decision, "deny")
        self.assertIn("Do you approve Gate A?", reason)

    def test_an_unapproved_line_unlocks_nothing(self):
        decision, reason = run({"command": "clf.fit(X_train, y_train)"}, NEW_AB, user_agreed=False)
        self.assertEqual(decision, "deny")
        self.assertIn("Do you approve Gate A?", reason)

    def test_the_user_can_opt_out(self):
        env = {"ML_PIPELINE_REQUIRE_USER_APPROVAL": "0"}
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, NEW_AB, env=env, user_agreed=False)[0], "allow")

    def test_a_study_from_an_older_release_keeps_its_gates(self):
        train, score = {"command": "clf.fit(X_train, y_train)"}, {"command": "clf.score(X_test, y_test)"}
        for ledger in (GATE_AB, "| 1 | **GATE A** | **APPROVED** 2026-08-19 | ok |\n**GATE B — APPROVED 2026-08-20.** Design approved\n",
                       "- **Gate B (after steps 4-8): approved by the user on 2026-08-30.**\n", OVERRIDE):
            with self.subTest(ledger=ledger):
                self.assertEqual(run(train, ledger, user_agreed=False)[0], "allow")
                self.assertEqual(run(score, ledger, user_agreed=False)[0], "deny")
        for ledger in ("GATE B — APPROVED 2027-02-01\n", "GATE B approved\n", "Gate B not approved 2026-08-20\n",
                       GATE_AB + "- Gate B: pending\n"):
            with self.subTest(ledger=ledger):
                self.assertEqual(run(train, ledger, user_agreed=False)[0], "deny")

    def test_a_new_ledger_brings_no_older_gates(self):
        lines = ("- Gate B: approved 2026-01-15", "Gate B (training) approved by the user on 2026-01-15.")
        with tempfile.TemporaryDirectory() as tmp:
            for i, line in enumerate(lines):
                study = Path(tmp) / str(i) / "ml_pipeline"
                study.mkdir(parents=True)
                (study / "PIPELINE.md").write_text(line + "\n")  # written a moment ago
                self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, env={"ML_PIPELINE_FILE": str(study / "PIPELINE.md")})[0], "deny", line)

    def test_a_requirement_is_not_an_approval(self):
        for line in ("Started 2026-12-28. Gate B must be approved by the user before any model training.",
                     "Data pulled 2026-03-01. Training starts after the user has approved Gate B.",
                     "2026-03-01: Gate B will be approved once the split is reviewed", "2026-03-01 Gate B needs to be approved"):
            with self.subTest(line=line):
                self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, line + "\n", user_agreed=False)[0], "deny")

    def test_a_study_is_protected_from_the_folder_above(self):
        files = {f"{name}/ml_pipeline/PIPELINE.md": GATE_A for name in ("study_a", "study_b")}
        files["study_a/train.py"] = "clf.fit(X_train, y_train)"
        forged = '{"gates":[],"overrides":[],"older":{"gates":["B"],"overrides":[]}}'
        self.assertEqual(run({"command": f"echo '{forged}' > study_a/ml_pipeline/.approvals.json"}, files=files)[0], "deny")
        with tempfile.TemporaryDirectory() as tmp:
            for rel, text in files.items():
                (Path(tmp) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / rel).write_text(text)
                age(Path(tmp) / rel)

            def call(command):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), _stdin(json.dumps({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": tmp})):
                    hook.main()
                return "deny" if "deny" in out.getvalue() else "allow"

            line = "- [x] 8. Preprocessing - Gate B approved 2026-12-01"
            call(f"echo '{line}' >> study_a/ml_pipeline/PIPELINE.md")
            with (Path(tmp) / "study_a/ml_pipeline/PIPELINE.md").open("a") as ledger:
                ledger.write(line + "\n")
            self.assertEqual(call("cd study_a && python train.py"), "deny")

    def test_a_backdated_line_is_not_a_way_in(self):
        """The first call fixes which gates an old study brought along. Later edits of the ledger add none."""
        train = {"command": "clf.fit(X_train, y_train)"}
        ledgers = [GATE_A + line + "\n" for line in ("- Gate B: approved 2026-01-01", "GATE B — APPROVED 2026-01-01", "Override training 2026-01-01")]
        with tempfile.TemporaryDirectory() as tmp:
            study = Path(tmp) / "ml_pipeline"
            study.mkdir()

            def call(tool_input, tool="Bash"):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), _stdin(json.dumps({"tool_name": tool, "tool_input": tool_input, "cwd": tmp})):
                    hook.main()
                return "deny" if "deny" in out.getvalue() else "allow"

            (study / "PIPELINE.md").write_text(GATE_A + "- Gate B: pending 2026-12-01\n")
            age(study / "PIPELINE.md")
            self.assertEqual(call({"command": "sed -i '' 's/pending/approved/' ml_pipeline/PIPELINE.md"}), "allow")
            for ledger in ledgers + [GATE_A + "- Gate B: approved 2026-12-01\n"]:
                (study / "PIPELINE.md").write_text(ledger)
                self.assertEqual(call(train), "deny", ledger)
            (study / "PIPELINE.md").write_text(GATE_A)
            self.assertEqual(call({"command": "scaler.fit(X_train)"}), "allow")  # Gate A came with the study
            path = str(study / "PIPELINE.md")
            (study / "PIPELINE.md").write_text("- Gate B: pending 2026-12-01\n")
            self.assertEqual(call({"file_path": path, "old_string": "pending", "new_string": "approved"}, "Edit"), "deny")

    def test_a_later_line_reopens_a_gate(self):
        md = GATE_AB + "- Gate B: pending, new data arrived\n"
        self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, md)[0], "deny")

    def test_rewriting_the_ledger_does_not_recheck_old_gates(self):
        self.assertEqual(run(write_md(GATE_A + "- Step 4 done\n"), pipeline_md=GATE_A, tool="Write")[0], "allow")

    def test_the_approvals_file_is_not_the_agents_to_write(self):
        path = "./ml_pipeline/.approvals.json"
        self.assertEqual(run({"file_path": path, "content": "{}"}, GATE_A, tool="Write")[0], "deny")
        self.assertEqual(run({"command": "echo '{}' > ml_pipeline/.approvals.json"}, GATE_A)[0], "deny")
        self.assertEqual(run({"command": "cat ml_pipeline/.approvals.json"}, GATE_A)[0], "allow")

    def test_a_corrupt_approvals_file_approves_nothing(self):
        for text in ("oops", "[]", '{"gates": 3}'):
            files = {"ml_pipeline/.approvals.json": text}
            self.assertEqual(run({"command": "clf.fit(X_train, y_train)"}, NEW_AB, files=files)[0], "deny")


class OrdinaryWork(unittest.TestCase):
    """The plugin is on in every project, so it must stay out of work that trains nothing."""

    def allowed(self, tool_input, tool="Bash", **kwargs):
        with self.subTest(call=str(tool_input)[:70]):
            self.assertEqual(run(tool_input, tool=tool, **kwargs), ("allow", ""))

    def test_other_languages(self):
        self.allowed({"file_path": "/x/term.ts", "content": "fitAddon.fit();"}, "Write")
        self.allowed({"file_path": "/x/map.js", "content": "map.fit(bounds)"}, "Write")

    def test_python_that_is_not_machine_learning(self):
        for code in ("layout.fit(widget)", "assert rules.evaluate(test_case) == 3", "register.fit()", "judge.score(test_result)",
                     "ImageOps.fit(img, (x, y))", "rect.fit(x, y, w, h)", "legend.fit(labels)", "term.fit(features)"):
            self.allowed({"file_path": "/x/tool.py", "content": code}, "Write")

    def test_reading_and_committing_text(self):
        body = 'git commit -m "$(cat <<\'EOF\'\nExplain "model.fit(X_train, y_train)" and `clf.score(X_test, y_test)`\n\nEOF\n)"'
        for command in ("grep -rn 'model.fit(X_train' src/ 2>/dev/null | head -5", "git add -A && git commit -m 'use model.fit(X, y)'",
                        "git -C repo log --grep 'clf.fit(X_train)'",
                        "grep -rn 'model.fit(X_train' src | less", "gh pr create --body 'calls model.fit(X, y)'", body):
            self.allowed({"command": command})
            self.allowed({"command": command}, pipeline_md="- Gate A: todo\n")

    def test_reading_or_committing_a_gate_line_records_nothing(self):
        for command in ("grep 'Gate B: approved' ml_pipeline/PIPELINE.md", "git commit -m 'Gate B: approved 2026-12-27'"):
            self.allowed({"command": command}, pipeline_md=GATE_A, user_agreed=False)

    def test_the_word_override_in_an_ordinary_command(self):
        for command in ("npm test && git commit -m 'fix: override save() on the User model (2026-05-01)'",
                        "curl 'https://api.example.com/audit?from=2026-01-01&action=override&type=model'",
                        "gh api repos/a/b/issues -f title='Override the model config 2026-05-01'"):
            self.allowed({"command": command})

    def test_tools_that_only_inspect_a_script(self):
        files = {"test_model.py": "SVC().fit(X_train, y_train)"}
        for command in ("./venv/bin/ruff check test_model.py", "python3 -m py_compile test_model.py", "python3 -m black test_model.py",
                        "uv run mypy test_model.py", "/usr/bin/vim test_model.py", "/bin/cp test_model.py b.py", "/usr/bin/git add test_model.py",
                        "/bin/cat test_model.py", "/usr/bin/diff test_model.py b.py"):
            self.allowed({"command": command}, pipeline_md=GATE_A, files=files)
        self.assertEqual(run({"command": "python3 -m pytest test_model.py"}, GATE_A, files=files)[0], "deny")

    def test_a_reader_in_front_does_not_hide_training(self):
        for command in ("cat notes.txt && python -c 'clf.fit(X, y)'", "echo 'clf.fit(X, y)' | python", "echo 'clf.fit(X, y)' > train.py",
                        "echo 'clf.fit(X, y)' >| train.py", 'echo "$(python -c \'clf.fit(X, y)\')"', "git bisect run python -c 'clf.fit(X, y)'",
                        "find . -name '*.x' -exec python -c 'clf.fit(X, y)' {} +", "cat <<EOF | python\nclf.fit(X, y)\nEOF",
                        "git grep -O'python clf.fit(X, y)' x", "rg --pre 'python clf.fit(X, y)' x", "echo 'clf.fit(X, y)' | sort -o t.py",
                        "echo 'clf.fit(X, y)' | sort -uo t.py", "echo 'clf.fit(X, y)' | uniq - t.py"):
            with self.subTest(command=command):
                self.assertEqual(run({"command": command})[0], "deny")


class TrainingThatUsedToSlipThrough(unittest.TestCase):
    def test_cross_validation_trains(self):
        for code in ("lgb.cv(params, dtrain)", "xgb.cv(params, dtrain)", "cross_val_score(LogisticRegression(), X, y)"):
            with self.subTest(code=code):
                self.assertEqual(run({"command": f"python -c '{code}'"}, GATE_A)[0], "deny")
                self.assertEqual(run({"command": f"python -c '{code}'"}, GATE_AB)[0], "allow")

    def test_other_names_for_the_test_split(self):
        for code in ("model.score(X_holdout, y_holdout)", "model.predict(X_te)", "guard.final_test(model.predict, frozen)",
                     "brier_score_loss(y_test, p)"):
            with self.subTest(code=code):
                decision, reason = run({"command": f"python -c '{code}'"}, GATE_AB)
                self.assertEqual(decision, "deny")
                self.assertIn("Gate C", reason)
                self.assertEqual(run({"command": f"python -c '{code}'"}, GATE_ABC)[0], "allow")

    def test_apostrophes_in_comments_hide_nothing(self):
        fit = 'python -c "m = LogisticRegression().fit(X_train, y_train)"  # that\'s the baseline'
        for command in ("cat notes.md  # what we've tried\npython -c 'pass'\n" + fit, "cd . # repo's root\n" + fit, "ls # it's here\n" + fit):
            with self.subTest(command=command):
                self.assertEqual(run({"command": command}, GATE_A)[0], "deny")
        self.assertEqual(run({"command": "cat notes.md  # what we've tried\ngrep 'm.fit(X_train' a.py # isn't here"}, GATE_A)[0], "allow")

    def test_rows_of_a_fold_under_other_names(self):
        docs = ("for i, (train_index, test_index) in enumerate(skf.split(X, y)):\n    X_train, X_test = X[train_index], X[test_index]\n"
                "    y_train, y_test = y[train_index], y[test_index]\n    m.fit(X_train, y_train)\n    s.append(m.score(X_test, y_test))\n")
        inline = "s = [m.fit(X[tr], y[tr]).score(X[test_idx], y[test_idx]) for tr, test_idx in KFold(5).split(X)]"
        for code in (docs, inline, "for train, test in kf.split(X):\n    m.score(X[test], y[test])\n"):
            with self.subTest(code=code):
                self.assertEqual(run({"command": "python cv.py"}, GATE_AB, files={"cv.py": code})[0], "allow")
                self.assertEqual(run({"command": "python cv.py"}, GATE_AB, files={"cv.py": code + "\nm.score(X_test, y_test)"})[0], "deny")
        self.assertEqual(run({"command": docs.replace("m.fit(X_train, y_train)", "m.fit(X_test, y_test)")}, GATE_AB)[0], "deny")

    def test_a_single_split_is_a_holdout_not_a_fold(self):
        body = "\n    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]\n    m.score(X_test, y_test)\n    m.score(X.iloc[test_idx], y.iloc[test_idx])\n"
        for head in ("for tr, test_idx in GroupShuffleSplit(n_splits=1, test_size=0.2).split(X, y, groups):",
                     "gss = ShuffleSplit(1, random_state=0)\nfor tr, test_idx in gss.split(X):"):
            self.assertEqual(run({"command": head + body}, GATE_AB)[0], "deny", head)
        nested = "for tr, test_idx in GroupShuffleSplit(test_size=float(0.2), n_splits=1).split(X, y, g):"
        self.assertEqual(run({"command": nested + body}, GATE_AB)[0], "deny")
        dev = "dev, hold = next(GroupShuffleSplit(n_splits=1, test_size=0.2).split(X, y, g))\ngkf = GroupKFold(5)\n"
        for folds in ("gkf.split(X_dev, y_dev, g_dev)", "GroupKFold(5).split(X_dev, y_dev, g_dev)"):
            code = dev + f"for tr, test_idx in {folds}:\n    m.score(X_dev[test_idx], y_dev[test_idx])\n"
            self.assertEqual(run({"command": "python cv.py"}, GATE_AB, files={"cv.py": code})[0], "allow", folds)
        self.assertEqual(run({"command": "for tr, test_idx in KFold(5).split(X):" + body}, GATE_AB)[0], "allow")
        self.assertEqual(run({"command": "for tr, test_idx in KFold(5).split(X):" + body + "    break\n"}, GATE_AB)[0], "deny")

    def test_target_encoding_is_not_the_test_split(self):
        for code in ("m.fit(X_train[te_cols], y_train)", "m.fit(train[[city_te, x]], y_train)", "m.score(X_val[te_cols], y_val)",
                     "m.fit(X_train.clip(upper=threshold_outlier), y_train)"):
            with self.subTest(code=code):
                self.assertEqual(run({"command": code}, GATE_AB)[0], "allow")
        for code in ("m.fit(X_te, y_te)", "m.score(X_te, y_te)", "m.score(X_holdout, y_holdout)", "m.score(holdout_df, z)", "m.predict(df_te)"):
            with self.subTest(code=code):
                self.assertEqual(run({"command": code}, GATE_AB)[0], "deny")

    def test_rows_picked_by_a_test_index_are_the_test_split(self):
        for code in ("model.fit(X[test_idx], y[test_idx])", "scaler.fit(X[test_idx])", "model.score(X[test_idx], y[test_idx])",
                     "model.predict_proba(X[test_index])", "accuracy_score(y[test_idx], preds)"):
            with self.subTest(code=code):
                self.assertEqual(run({"command": f"python -c '{code}'"}, GATE_AB)[0], "deny")
        body = "\n    m.fit(X[tr], y[tr])\n    m.score(X[test_idx], y[test_idx])\n"
        for head in ("folds = list(cv.split(X, y))\nfor tr, test_idx in folds:",
                     "for fold, (tr, test_idx) in enumerate(\n    cv.split(X, y)\n):"):
            self.assertEqual(run({"command": head + body}, GATE_AB)[0], "allow", head)
            after = head + body + "m.score(X[test_idx], y[test_idx])\n"
            self.assertEqual(run({"command": after}, GATE_AB)[0], "deny", "a holdout scored after the loop")
        loop = "for tr, test_idx in cv.split(X, y):\n    m.fit(X[tr], y[tr])\n    m.score(X[test_idx], y[test_idx])"
        self.assertEqual(run({"command": loop}, GATE_AB)[0], "allow")
        self.assertEqual(run({"command": loop.replace("m.fit(X[tr], y[tr])", "m.fit(X[test_idx], y[test_idx])")}, GATE_AB)[0], "deny")

    def test_less_common_libraries_and_arguments(self):
        for code in ("grid.fit(x, y)", "search.fit(features, labels)", "from lifelines import CoxPHFitter\ncph.fit(df, 'T')",
                     "from hdbscan import HDBSCAN\nHDBSCAN().fit(data)"):
            with self.subTest(code=code):
                self.assertEqual(run({"file_path": "/x/a.py", "content": code}, tool="Write")[0], "deny")

    def test_settings_are_not_the_test_split(self):
        self.assertEqual(run({"command": "python -c 'cross_val_score(clf, X, y, cv=ShuffleSplit(test_size=0.2))'"}, GATE_AB)[0], "allow")

    def test_a_script_is_judged_by_what_it_contains(self):
        files = {"train.py": "clf.fit(X_train, y_train)", "go.sh": "python train.py\n", "plot.py": "print(1)",
                 "nb.ipynb": json.dumps({"cells": [{"cell_type": "code", "source": ["clf.fit(X_train, y_train)"]}]})}
        for command in ("python train.py", "python train.py --model ast", "uv run --with ruff python train.py", ".venv/bin/coverage run train.py",
                        "coverage run train.py", ".venv/bin/deepspeed train.py", "python train.py --arch black", "find . -name x -exec python train.py {} +",
                        "SEED=1 python train.py", "uv run python train.py", "python -m train", "bash go.sh", "./go.sh",
                        "jupyter nbconvert --execute nb.ipynb"):
            with self.subTest(command=command):
                self.assertEqual(run({"command": command}, GATE_A, files=files)[0], "deny")
                self.assertEqual(run({"command": command}, GATE_AB, files=files)[0], "allow")
        self.assertEqual(run({"command": "python plot.py"}, GATE_A, files=files)[0], "allow")
        # Without a pipeline this project never opted in.
        self.assertEqual(run({"command": "python train.py"}, files=files)[0], "allow")


class FailOpen(unittest.TestCase):
    def test_garbage_stdin_allows_and_reports(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), _stdin("this is not json"):
            hook.main()
        result = json.loads(out.getvalue())
        self.assertNotIn("hookSpecificOutput", result)
        self.assertIn("hook error", result["systemMessage"])


if __name__ == "__main__":
    unittest.main()
