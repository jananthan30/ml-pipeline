"""Offline CSV controller tests. The AI decisions here are deliberately scripted."""

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

import mlpipeline_csv as csv  # noqa: E402  (use the selected controller checkout)
import mlpipeline_gate as gate  # noqa: E402  (use the selected controller checkout)
import mlpipeline_ops as ops  # noqa: E402  (use the selected controller checkout)


class CsvTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "data set.csv"
        self.out = self.folder / "data set-study" / "ml_pipeline"
        rng = np.random.default_rng(914)
        x = rng.normal(size=160)
        self.frame = pd.DataFrame(
            dict(
                x=x,
                malic_acid=rng.integers(0, 15, len(x)),
                color=np.where(x > 0, "blue", "red"),
                z=rng.normal(size=len(x)),
                y=(x + rng.normal(size=len(x)) > 0).astype(int),
            )
        )
        self.frame.to_csv(self.path, index=False)

    def args(self, *extra):
        return csv.parse(["run", str(self.path), "--target", "y", *extra])

    def test_no_output_on_invalid_header_or_ambiguous_target(self):
        for header in ("x,y,y", "x,z", "x,,y"):
            self.path.write_text(header + "\n")
            with self.assertRaises(ValueError):
                csv.run_study(self.args())
            self.assertFalse(self.out.parent.exists())

    def test_missing_time_or_duplicate_names_fail_closed(self):
        with self.assertRaises(ValueError):
            csv.load(self.args("--time", "missing"))
        with self.assertRaises(ValueError):
            csv.load(self.args("--drop", "y"))
        self.frame["date"] = self.frame["paid_at"] = "2026-01-01"
        self.frame.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "multiple possible timestamps"):
            csv.load(self.args())

    def study(self, *extra, target="y", reviewer=None):
        """Run a whole offline study on self.frame and return its folder and summary."""
        self.frame.to_csv(self.path, index=False)
        args = csv.parse(["run", str(self.path), "--target", target, "--mode", "fast", *extra])
        reviewer = reviewer or (lambda *_: dict(decision="PASS", reason="Offline"))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            csv.run_study(args, lambda a, root: csv.Study(a, root, reviewer))
        self.log = log.getvalue()
        return csv.read(self.out, "study.json")

    def contract(self, *extra, target="y"):
        self.frame.to_csv(self.path, index=False)
        folder = Path(tempfile.mkdtemp(dir=self.folder))
        study = csv.Study(csv.parse(["run", str(self.path), "--target", target, *extra]), folder)
        study.inspect_data()
        study.contract()
        return study

    def test_rare_text_class_is_scored_monitored_and_kept_local(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=900)
        fraud = rng.random(900) < 1 / (1 + np.exp(2.5 - 2 * x))
        self.frame = pd.DataFrame(dict(x=x, z=rng.normal(size=900), y=np.where(fraud, "fraud", "legit")))
        sent = []

        def review(evidence, *_):
            sent.append(json.dumps(evidence))
            return dict(decision="PASS", reason="Offline")

        summary = self.study("--mode", "balanced", "--seconds", "2", reviewer=review)
        self.assertEqual(summary["status"], "complete", summary["reason"])
        self.assertEqual(csv.read(self.out, "inference.json")["positive_class"], "fraud")
        self.assertLess(summary["baseline"]["dummy"], 0.4)  # the dummy scores the share of the scored class
        self.assertEqual(summary["scored_class"]["rule"], "rarer class in training")
        page = (self.out / "index.html").read_text()
        self.assertIn("Scored class", page)
        self.assertIn("fraud", page)
        for text in sent:
            self.assertNotIn("fraud", text)
            self.assertNotIn("legit", text)

        runtime = ops.Runtime(self.out)
        risk, event = runtime.evaluate(self.frame)
        self.assertGreater(np.mean(np.array(risk)[fraud]), np.mean(np.array(risk)[~fraud]))
        self.assertLess(event["score"], 0.95)
        self.assertEqual(event["alerts"], [])
        # A study saved by v1.3.0 has no recorded class and keeps its old meaning.
        del runtime.ref["positive"]
        self.assertAlmostEqual(runtime.evaluate(self.frame)[0][0], 1 - risk[0], places=9)

    def test_choice_of_scored_class(self):
        def pick(labels, requested=None):
            return csv.positive_class(pd.Series(labels), requested)[0]

        self.assertEqual(pick([0.0] * 2 + [1.0] * 8), 1.0)
        self.assertEqual(pick(["no"] * 2 + ["yes"] * 8), "yes")
        self.assertEqual(pick(["-"] * 2 + ["+"] * 8), "+")
        self.assertEqual(pick(["Churned"] * 2 + ["No"] * 8), "Churned")
        self.assertEqual(pick(["default"] * 2 + ["paid"] * 8), "default")
        self.assertEqual(pick(["a"] * 5 + ["b"] * 5), "b")
        self.assertEqual(pick(["fraud"] * 2 + ["legit"] * 8, "legit"), "legit")
        self.assertEqual(pick([0.0] * 2 + [1.0] * 8, "0"), 0.0)
        with self.assertRaisesRegex(ValueError, "--positive"):
            pick(["a", "b"], "c")

    def test_unique_integers_and_placeholder_cells_stay_predictors(self):
        rng = np.random.default_rng(4)
        income = rng.choice(np.arange(20_000, 200_000), 400, replace=False)
        self.frame = pd.DataFrame(dict(income=income.astype(str), z=rng.normal(size=400)))
        self.frame["y"] = income * 3 + rng.normal(0, 60_000, 400)
        self.frame.loc[::40, "income"] = "?"
        summary = self.study()
        self.assertEqual(summary["status"], "complete", summary["reason"])
        self.assertEqual(summary["features"], ["income", "z"])
        self.assertLess(summary["holdout"], 0.6 * summary["baseline"]["dummy"])

    def test_every_left_out_column_has_a_reason_and_a_way_back(self):
        n = len(self.frame)
        rng = np.random.default_rng(6)
        self.frame["final_area"] = rng.normal(size=n)
        self.frame["ticket_id"] = rng.choice(10**6, n, replace=False)
        self.frame["size"] = [f"{v:.4f}" for v in rng.normal(size=n)]
        self.frame.loc[::10, "size"] = "12 cm"
        self.frame["fixed"] = 1
        study = self.contract()
        reasons = study.summary["excluded"]
        self.assertEqual(set(reasons), {"final_area", "ticket_id", "size", "fixed"})
        self.assertIn("name suggests", reasons["final_area"])
        self.assertIn("mostly numbers", reasons["size"])
        self.assertNotIn("12 cm", json.dumps(study.summary))
        kept = self.contract("--keep", "final_area")
        self.assertIn("final_area", kept.features)
        self.assertIn("Kept", kept.summary["contract"]["leakage_resolutions"]["final_area"])
        with self.assertRaises(ValueError):
            csv.load(self.args("--keep", "x", "--drop", "x"))

    def test_a_kept_entity_column_still_groups_the_split(self):
        self.frame["CUSTID"] = [f"c{i // 4}" for i in range(len(self.frame))]
        plain, kept = self.contract(), self.contract("--keep", "CUSTID")
        self.assertEqual((plain.args.group, kept.args.group), ("CUSTID", "CUSTID"))
        self.assertNotIn("CUSTID", plain.features)
        self.assertIn("CUSTID", kept.features)

    def sales(self):
        days = pd.date_range("2024-01-01", periods=40).strftime("%Y-%m-%d")
        rng = np.random.default_rng(3)
        rows = [(day, shop, int(rng.random() < 0.3), 100 + 20 * shop + rng.normal()) for day in days for shop in range(5)]
        self.frame = pd.DataFrame(rows, columns=["day", "store_id", "promo", "y"])

    def test_known_entities_can_be_forecast_on_later_dates(self):
        self.sales()
        blocked = self.study()
        self.assertEqual(blocked["status"], "blocked")
        self.assertIn("--keep store_id", blocked["reason"])
        shutil.rmtree(self.out.parent)
        done = self.study("--keep", "store_id")
        self.assertEqual((done["status"], done["split"]["split"]), ("complete", "time"), done["reason"])
        self.assertIn("store_id values already seen in training", done["contract"]["horizon"])
        self.assertLess(done["holdout"], 0.3 * done["baseline"]["dummy"])

    def test_the_contract_counts_entities_that_are_new_in_the_test(self):
        self.sales()
        self.frame = self.frame[(self.frame["store_id"] < 3) | (self.frame["day"] >= "2024-02-05")]
        horizon = self.contract("--keep", "store_id").summary["contract"]["horizon"]
        self.assertRegex(horizon, r"\d+% of the final test rows hold store_id values not seen in training")

    def test_a_record_number_groups_the_split(self):
        self.frame["mrn"] = 70000 + np.arange(len(self.frame)) // 4
        study = self.contract()
        self.assertEqual(study.args.group, "mrn")
        self.assertNotIn("mrn", study.features)

    def test_a_kept_entity_finishes_the_study(self):
        self.frame["customer_id"] = np.arange(len(self.frame)) // 4
        done = self.study("--keep", "customer_id")
        self.assertEqual((done["status"], done["split"]["split"]), ("complete", "group"), done["reason"])
        shutil.rmtree(self.out.parent)
        self.assertEqual(self.study("--group", "customer_id", "--keep", "customer_id")["status"], "complete")

    def test_serving_treats_blank_and_infinite_cells_as_training_did(self):
        self.frame["color"] = self.frame["color"].mask(np.arange(len(self.frame)) % 4 == 0)
        self.assertEqual(self.study()["status"], "complete")
        runtime = ops.Runtime(self.out)
        rows = self.frame.drop(columns="y").head(8).assign(z=np.nan)
        expected = runtime.evaluate(rows)[0]
        self.assertEqual(runtime.evaluate(rows.assign(z=np.inf, color=rows["color"].fillna("")))[0], expected)

    def test_a_clean_small_batch_raises_no_quality_alarm(self):
        for reg in (True, False):
            rng = np.random.default_rng(11)

            def draw(n):
                x = rng.normal(size=n)
                noisy = x + rng.normal(size=n)
                return pd.DataFrame({"x": x, "w": rng.normal(size=n), "y": noisy if reg else (noisy > 0).astype(int)})

            self.frame = draw(1500)
            self.study()
            runtime = ops.Runtime(self.out)
            shutil.rmtree(self.out.parent)
            for size in (12, 40, 150):
                alarms = sum("quality degradation" in runtime.evaluate(draw(size))[1]["alerts"] for _ in range(60))
                self.assertLessEqual(alarms, 6, (reg, size))
            broken = draw(150)
            broken["y"] = broken["y"].sample(frac=1, random_state=0).to_numpy()
            self.assertIn("quality degradation", runtime.evaluate(broken)[1]["alerts"])

    def test_two_digit_years_are_refused(self):
        self.frame["date"] = pd.date_range("2024-01-01", periods=len(self.frame)).strftime("%d/%m/%y")
        self.frame.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            csv.load(self.args())

    def test_one_date_among_codes_changes_nothing(self):
        self.frame["batch_code"] = ["2019-05-04"] + [f"b{i}" for i in range(len(self.frame) - 1)]
        self.assertIsNone(self.contract().args.time)

    def test_a_yes_or_blank_flag_is_used_and_served(self):
        n = len(self.frame)
        coupon = np.arange(n) % 3 == 0
        self.frame = pd.DataFrame({"coupon": np.where(coupon, "yes", None), "paid": np.where(np.arange(n) % 5 < 2, 1, None),
                                   "z": np.random.default_rng(2).normal(size=n), "y": 100 + 40 * coupon + 25 * (np.arange(n) % 5 < 2) + np.random.default_rng(1).normal(size=n)})
        done = self.study()
        self.assertEqual(done["features"], ["coupon", "paid", "z"])
        self.assertLess(done["holdout"], 0.25 * done["baseline"]["dummy"])
        runtime = ops.Runtime(self.out)
        high, low = runtime.evaluate(pd.DataFrame([dict(coupon="yes", paid=1, z=0.0), dict(coupon=None, paid=None, z=0.0)]))[0]
        self.assertGreater(high - low, 40)

    def test_an_infinite_cell_counts_as_missing(self):
        self.frame["z"] = self.frame["z"].astype(object)
        self.frame.loc[3, "z"] = "inf"
        self.assertEqual(self.study()["status"], "complete")

    def test_json_booleans_reach_the_level_they_mean(self):
        flag = np.arange(len(self.frame)) % 2 == 0
        self.frame["member"] = np.where(flag, "true", "false")
        self.frame["y"] = 10.0 * flag + self.frame["z"]
        self.study()
        runtime = ops.Runtime(self.out)
        rows = self.frame.drop(columns="y").head(20)
        as_text, _ = runtime.evaluate(rows)
        as_bool, event = runtime.evaluate(rows.assign(member=rows["member"] == "true"))
        self.assertEqual(as_text, as_bool)
        self.assertNotIn("member unseen levels", event["alerts"])

    def test_an_explicit_group_is_never_given_up(self):
        self.sales()
        self.assertEqual(self.study("--group", "store_id", "--keep", "promo")["status"], "blocked")

    def test_dates_in_day_month_order_set_the_split(self):
        self.frame["seen"] = pd.date_range("2024-01-13", periods=len(self.frame)).strftime("%d/%m/%Y")
        study = self.contract()
        self.assertEqual(study.args.time, "seen")
        self.assertEqual(study.raw["seen"].max(), pd.Timestamp("2024-01-13") + pd.Timedelta(days=95))

    def test_a_birth_date_does_not_set_the_split(self):
        self.frame["birth_date"] = pd.date_range("1950-01-01", periods=len(self.frame), freq="90D").strftime("%Y-%m-%d")
        done = self.study()
        self.assertEqual((done["status"], done["split"]["split"]), ("complete", "random"), done["reason"])
        self.assertIn("birth_date", done["excluded"])

    def test_a_leak_through_an_amount_is_left_out(self):
        self.frame["closing_fee"] = np.where(self.frame["y"] == 1, np.arange(len(self.frame)) + 5.5, 0)
        done = self.study("--drop", "z")
        self.assertIn("possible leakage", done["excluded"]["closing_fee"])
        self.assertEqual(done["excluded"]["z"], "dropped by the operator")
        self.assertNotIn("almost perfect", done["errors"])
        shutil.rmtree(self.out.parent)
        self.assertIn("almost perfect", self.study("--keep", "closing_fee")["errors"])

    def test_a_two_valued_code_is_not_an_entity(self):
        self.frame["gender_id"] = np.arange(len(self.frame)) % 2 + 1
        study = self.contract("--keep", "gender_id")
        self.assertIsNone(study.args.group)
        self.assertIn("gender_id", study.features)

    def test_a_few_patients_still_group_the_split(self):
        self.frame["patient_id"] = np.arange(len(self.frame)) % 4
        self.assertEqual(self.contract().args.group, "patient_id")

    def test_serving_reference_fails_before_the_holdout_is_spent(self):
        with patch("mlpipeline_ops.reference", side_effect=ValueError("cannot describe")):
            summary = self.study()
        self.assertEqual(summary["status"], "blocked")
        self.assertFalse((self.out / csv.checks.RECEIPT).exists())

    def test_kept_column_completes_and_exclusions_are_printed(self):
        self.frame["final_area"] = np.random.default_rng(6).normal(size=len(self.frame))
        self.frame["ticket_id"] = np.arange(len(self.frame)) * 7919
        summary = self.study("--keep", "final_area")
        self.assertEqual(summary["status"], "complete", summary["reason"])
        self.assertIn("Left out ticket_id", self.log)
        self.assertIn("ticket_id", (self.out / "index.html").read_text())

    def test_numbers_named_like_times(self):
        n = len(self.frame)
        self.frame["response_time"] = np.random.default_rng(7).random(n).round(4)
        self.assertIn("response_time", self.contract().features)
        for name, values in (("time", range(n)), ("event_time", 1_700_000_000 + np.arange(n) * 60),
                             ("visit_date", [20240101 + i % 28 for i in range(n)])):
            with self.subTest(name=name):
                self.frame[name] = values
                with self.assertRaisesRegex(ValueError, "--keep"):
                    self.contract()
                del self.frame[name]
        self.frame["service_time"] = np.where(np.arange(n) % 2, "morning", "evening")
        with self.assertRaisesRegex(ValueError, "cannot read 'service_time' as dates"):
            self.contract()
        self.assertIn("service_time", self.contract("--keep", "service_time").features)
        self.frame["paid_at"] = "2026-01-01"
        with self.assertRaisesRegex(ValueError, "holds dates"):
            self.contract("--keep", "service_time", "--keep", "paid_at")

    def test_capital_paid_is_a_feature_not_an_entity(self):
        self.frame["PAID"] = np.arange(len(self.frame)) % 2 * 3
        study = self.contract()
        self.assertIsNone(study.args.group)
        self.assertIn("PAID", study.features)

    def test_mixed_labels_stop_before_the_holdout_is_spent(self):
        rng = np.random.default_rng(8)
        self.frame["y"] = rng.normal(size=len(self.frame)).round(4).astype(str)
        test_row = np.random.default_rng(17).permutation(len(self.frame))[0]
        self.frame.loc[test_row, "y"] = "n.d."
        summary = self.study()
        self.assertEqual(summary["status"], "blocked")
        self.assertIn("mixes numbers", summary["reason"])
        self.assertFalse((self.out / csv.checks.RECEIPT).exists())

    def test_question_mark_label_counts_as_unlabeled(self):
        self.frame["y"] = self.frame["y"].astype(str)
        self.frame.loc[:4, "y"] = "?"
        self.assertEqual(self.contract().summary["contract"]["metric"], "average_precision")

    def test_preserve_existing_project_and_budget(self):
        self.out.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            csv.run_study(self.args())
        with self.assertRaisesRegex(ValueError, "budget"):
            csv.run_study(self.args("--max-calls", "3"))

    def test_contract_groups_repeated_customer_but_not_acid(self):
        self.frame["customer_id"] = np.arange(len(self.frame)) // 2
        self.frame.to_csv(self.path, index=False)
        self.out.mkdir(parents=True)
        study = csv.Study(self.args(), self.out)
        study.inspect_data()
        study.contract()
        self.assertEqual(study.args.group, "customer_id")
        self.assertIn("malic_acid", study.features)
        self.assertNotIn("customer_id", study.features)

    def test_gate_refusal_blocks_fitting_and_escapes_html(self):
        def stop(evidence, actions, timeout):
            return dict(decision="BLOCK", reason="Ambiguous <script>bad()</script>")

        with contextlib.redirect_stdout(io.StringIO()), patch.object(csv.Study, "fit") as fit:
            code = csv.run_study(self.args(), lambda args, root: csv.Study(args, root, stop))
        self.assertEqual(code, 1)
        fit.assert_not_called()
        self.assertEqual(csv.read(self.out, "study.json")["gates"], [])
        self.assertIn("&lt;script&gt;", (self.out / "index.html").read_text())
        self.assertFalse((self.out / ".test_used.json").exists())

    def test_review_runtime_rejects_tool_events(self):
        events = [
            dict(type="item.completed", item=dict(type="command_execution")),
            dict(type="turn.completed"),
        ]
        proc = subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, events)), "")
        with patch.object(gate.subprocess, "run", return_value=proc):
            with self.assertRaisesRegex(ValueError, "unexpected action"):
                gate.review({}, (), 10)

    def test_adaptive_trial_frozen_model_and_single_receipt(self):
        gates = []

        def decide(evidence, actions, timeout):
            gates.append(evidence["gate"])
            return dict(decision=actions[0] if actions else "PASS", reason="Offline gate test")

        before = csv.digest(self.path)
        with contextlib.redirect_stdout(io.StringIO()):
            code = csv.run_study(
                self.args("--experiments", "4"), lambda args, root: csv.Study(args, root, decide)
            )
        summary = csv.read(self.out, "study.json")
        self.assertEqual(code, 0, summary["reason"])
        self.assertEqual(gates, list("ABCCD"))
        self.assertEqual(summary["ai_calls"], 5)
        self.assertEqual(summary["contract"]["group_col"], None)
        self.assertEqual(summary["contract"]["metric"], "average_precision")
        self.assertEqual(summary["validation"][-1]["family"], "shallower boosting")
        self.assertEqual(csv.read(self.out, csv.checks.GUARD)["test_touches"], 1)
        self.assertEqual(summary["holdout"], csv.read(self.out, csv.checks.RECEIPT)["score"])
        self.assertEqual(before, csv.digest(self.path))
        workflow = csv.read(self.out, "workflow.json")
        csv.checks.unchanged(self.out, workflow)
        self.assertEqual(workflow["status"], "complete")
        self.assertEqual(set(workflow["gates"]), set("ABCD"))
        self.assertEqual(summary["selected"], workflow["best"]["family"])
        for name in csv.NOTEBOOKS.values():
            self.assertTrue((self.out / name).is_file())
        self.assertIn("linear", (self.out / "index.html").read_text())


if __name__ == "__main__":
    unittest.main()
