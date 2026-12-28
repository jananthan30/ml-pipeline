"""Tests for lib/mlpipeline_guard.py. Run with the dev venv:
    .venv/bin/python -m unittest tests/test_mlpipeline_guard.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
try:
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover - the stdlib suite skips this file
    raise unittest.SkipTest("pandas/numpy not installed; run with .venv/bin/python")
import mlpipeline_guard as guard  # noqa: E402


def frame(n=1000, seed=0, dates=False):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.integers(0, 5, size=n), "y": rng.integers(0, 2, size=n)})
    if dates:
        df["date"] = pd.date_range("2024-01-01", periods=n, freq="h")
    return df


class Split(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "ml_pipeline"

    def tearDown(self):
        self.tmp.cleanup()

    def test_sizes_and_state_file(self):
        tr, va, te = guard.split(frame(), target="y", state_dir=self.state)
        self.assertEqual(len(tr) + len(va) + len(te), 1000)
        self.assertAlmostEqual(len(te) / 1000, 0.2, delta=0.02)
        state = json.loads((self.state / guard.STATE_FILE).read_text())
        self.assertEqual(state["test_touches"], 0)
        self.assertEqual(state["n_test"], len(te))
        self.assertEqual(state["split"], "stratified")

    def test_stratified_keeps_class_balance(self):
        df = frame()
        _, _, te = guard.split(df, target="y", state_dir=self.state)
        self.assertAlmostEqual(te.y.mean(), df.y.mean(), delta=0.03)

    def test_temporal_split_is_chronological(self):
        tr, va, te = guard.split(frame(dates=True), target="y", time_col="date", state_dir=self.state)
        self.assertLess(tr.date.max(), va.date.min())
        self.assertLess(va.date.max(), te.date.min())

    def test_datetime_column_without_time_col_raises(self):
        with self.assertRaises(guard.TemporalSplitRequired):
            guard.split(frame(dates=True), target="y", state_dir=self.state)

    def test_group_split_keeps_groups_together(self):
        df = frame()
        df["patient"] = df.index // 10
        tr, va, te = guard.split(df, target="y", group_col="patient", state_dir=self.state)
        self.assertFalse(set(tr.patient) & set(te.patient))
        self.assertFalse(set(va.patient) & set(te.patient))
        self.assertFalse(set(tr.patient) & set(va.patient))

    def test_duplicates_are_dropped_before_splitting(self):
        df = pd.concat([frame(200)] * 2, ignore_index=True)  # every row twice
        tr, va, te = guard.split(df, target="y", state_dir=self.state)
        self.assertEqual(len(tr) + len(va) + len(te), 200)
        self.assertEqual(json.loads((self.state / guard.STATE_FILE).read_text())["duplicates_dropped"], 200)

    def test_check_no_overlap_raises(self):
        df = frame(50)
        with self.assertRaises(guard.OverlapLeakage):
            guard.check_no_overlap(df.iloc[:30], df.iloc[25:])

    def test_bad_sizes_rejected(self):
        with self.assertRaises(ValueError):
            guard.split(frame(), target="y", test_size=0.6, val_size=0.5, state_dir=self.state)



class FinalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "ml_pipeline"
        self.md = self.state / "PIPELINE.md"
        self.tr, self.va, self.te = guard.split(frame(), target="y", state_dir=self.state)
        self.md.write_text("- Gate C: approved 2026-09-18\n")

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def acc(y_true, y_pred):
        return float((y_true == y_pred).mean())

    @staticmethod
    def predict(X):
        return np.zeros(len(X), dtype=int)

    def _run(self, test):
        return guard.final_test(self.predict, test, target="y", metric_fn=self.acc,
                                state_dir=self.state, pipeline_md=self.md)

    def test_first_touch_scores_logs_and_counts(self):
        score = self._run(self.te)
        self.assertAlmostEqual(score, 1 - self.te.y.mean(), places=6)
        self.assertIn("Step 14 final test: acc=", self.md.read_text())
        self.assertEqual(json.loads((self.state / guard.STATE_FILE).read_text())["test_touches"], 1)

    def test_second_touch_raises(self):
        self._run(self.te)
        with self.assertRaises(guard.TestSetAlreadyUsed):
            self._run(self.te)

    def test_override_line_permits_second_touch(self):
        self._run(self.te)
        self.md.write_text(self.md.read_text() +
                           "- Override: final test - user approved a second evaluation 2026-09-18 - reason: new strategy\n")
        self._run(self.te)

    def test_tampered_test_set_raises(self):
        with self.assertRaises(guard.TestSetTampered):
            self._run(self.va)

    def test_no_split_state_raises(self):
        (self.state / guard.STATE_FILE).unlink()
        with self.assertRaises(guard.LeakageError):
            self._run(self.te)


class Profile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "ml_pipeline"

    def tearDown(self):
        self.tmp.cleanup()

    def _df(self, n=1000, seed=0):
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, size=n)
        return pd.DataFrame({
            "age": rng.normal(50, 12, size=n),
            "zip": rng.integers(90000, 90400, size=n).astype(str),          # 400 levels -> high cardinality
            "flag": rng.integers(0, 2, size=n).astype(bool),
            "notes": ["x" * 40 + str(i) for i in range(n)],                 # long strings -> text
            "patient_id": np.arange(n),                                     # unique ints -> id
            "admitted_at": pd.date_range("2024-01-01", periods=n, freq="h"),
            "y": y,
        })

    def test_column_kinds(self):
        p = guard.profile(self._df(), target="y", time_col="admitted_at", state_dir=self.state)
        kinds = {c: p["columns"][c]["kind"] for c in p["columns"]}
        self.assertEqual(kinds["age"], "numeric")
        self.assertEqual(kinds["zip"], "categorical")
        self.assertEqual(kinds["flag"], "bool")
        self.assertEqual(kinds["notes"], "text")
        self.assertEqual(kinds["patient_id"], "id")
        self.assertEqual(kinds["admitted_at"], "datetime")

    def test_measurements_are_not_ids(self):
        rng = np.random.default_rng(5)
        n = 600
        df = pd.DataFrame({
            "income": rng.choice(np.arange(20_000, 200_000), n, replace=False),     # unique integers, a measurement
            "population": rng.integers(1_000, 9_000_000, n).astype(float),
            "row": rng.permutation(n),                                               # a counter under any name
            "account_number": rng.choice(np.arange(10**7, 10**8), n, replace=False),
            "customerID": rng.choice(np.arange(10**7, 10**8), n, replace=False),
            "y": rng.integers(0, 2, n),
        })
        for frame_ in (df, df.sample(frac=0.6, random_state=1)):
            kinds = {c: i["kind"] for c, i in guard.profile(frame_, target="y", state_dir=self.state)["columns"].items()}
            self.assertEqual({c for c, k in kinds.items() if k == "id"}, {"row", "account_number", "customerID"})
            self.assertEqual({kinds["income"], kinds["population"]}, {"numeric"})

    def test_sparse_registry_numbers_are_ids(self):
        values = np.random.default_rng(2).choice(np.arange(10**7, 10**9), 400, replace=False)
        for name in ("MRN", "PassengerNum", "msisdn", "CUSTID", "imei"):
            self.assertEqual(guard._column_kind(pd.Series(values, name=name)), "id", name)

    def test_names(self):
        for name in ("id", "ID", "customer_id", "customerID", "CustomerId", "CUSTOMER_ID", "userid", "ORDERID", "site-id", "CUSTID",
                     "EMPID", "PASSENGERID", "UID", "pid", "custid", "tripid", "encounterid", "MemberID", "guid", "stationid", "subid",
                     "hadmid", "stayid", "admissionid", "unitid", "businessid"):
            self.assertTrue(guard.id_name(name), name)
        for name in ("PAID", "paid", "valid", "malic_acid", "COVID", "idle", "humid", "VOID", "FLUID", "steroid",
                     "Hybrid", "lipid", "is_prepaid", "takes_nsaid", "city_madrid",
                     "overpaid", "carotid", "longcovid", "antacid", "resid", "NSAID", "is_recid", "two_year_recid"):
            self.assertFalse(guard.id_name(name), name)
        for name in ("final_status", "FinalStatus", "discharge_outcome", "testresult", "days_after", "total_y", "outcomecode",
                     "TARGETFLAG", "resulted_in_churn"):
            self.assertTrue(guard._leak_name(name), name)
        for name in ("aftermarket_price", "factual", "y_position", "age"):
            self.assertFalse(guard._leak_name(name), name)

    def test_shape_target_and_file(self):
        p = guard.profile(self._df(), target="y", time_col="admitted_at", state_dir=self.state)
        self.assertEqual(p["shape"]["n_rows"], 1000)
        self.assertEqual(p["target"]["task"], "binary")
        self.assertAlmostEqual(sum(p["target"]["class_balance"].values()), 1.0, places=3)
        self.assertIn("zip", p["high_cardinality_categoricals"])
        self.assertIn("patient_id", p["entity_candidates"])
        self.assertEqual(json.loads((self.state / guard.PROFILE_FILE).read_text())["shape"]["n_rows"], 1000)

    def test_missing_and_duplicates(self):
        df = self._df(200)
        df.loc[:19, "age"] = np.nan
        df = pd.concat([df, df.iloc[:50]], ignore_index=True)
        p = guard.profile(df, target="y", time_col="admitted_at", state_dir=self.state)
        self.assertAlmostEqual(p["columns"]["age"]["missing_frac"], 40 / 250, places=3)  # 20 NaN + 20 in the duplicated rows
        self.assertAlmostEqual(p["duplicates"]["exact_row_frac"], 50 / 250, places=3)

    def test_regression_and_multiclass_targets(self):
        df = self._df()
        df["amount"] = np.random.default_rng(1).normal(size=len(df))
        self.assertEqual(guard.profile(df, target="amount", time_col="admitted_at", state_dir=self.state)["target"]["task"], "regression")
        df["cls"] = np.random.default_rng(2).integers(0, 4, size=len(df))
        self.assertEqual(guard.profile(df, target="cls", time_col="admitted_at", state_dir=self.state)["target"]["task"], "multiclass")

    def test_leakage_suspects(self):
        df = self._df()
        df["risk_final"] = df["y"] + np.random.default_rng(3).normal(0, 0.01, size=len(df))   # |corr| > 0.95
        df["discharge_outcome"] = "a"                                                            # name rule
        df["y_copy_cat"] = df["y"].astype(str)                                                   # purity rule
        df["recorded_at"] = df["admitted_at"] + pd.Timedelta(days=3)                              # later than time_col
        p = guard.profile(df, target="y", time_col="admitted_at", state_dir=self.state)
        flagged = {s["column"] for s in p["leakage_suspects"]}
        self.assertTrue({"risk_final", "discharge_outcome", "y_copy_cat", "recorded_at"} <= flagged, flagged)
        self.assertNotIn("age", flagged)

    def _suspects(self, df, target="y"):
        return {s["column"] for s in guard.profile(df, target=target, state_dir=self.state)["leakage_suspects"]}

    def test_a_rare_event_does_not_make_every_category_a_leak(self):
        rng = np.random.default_rng(4)
        y = (np.arange(4000) % 100 == 0).astype(int)  # 1% positive, so any column is 99% "pure"
        df = pd.DataFrame({"country": rng.choice(list("abcde"), 4000), "y": y})
        df["chargeback"] = np.where((y == 1) & (rng.random(4000) < 0.9), "open", "none")
        self.assertEqual(self._suspects(df), {"chargeback"})

    def test_numeric_leaks_that_are_not_a_straight_line(self):
        rng = np.random.default_rng(5)
        n = 1200
        y = rng.integers(0, 2, n)
        fee = rng.exponential(30, n) + 1
        df = pd.DataFrame({"usage": rng.normal(size=n) + y, "closing_fee": np.where(y == 1, fee, 0),
                           "refund": np.where(y == 1, fee, np.nan), "y": y})
        self.assertEqual(self._suspects(df), {"closing_fee", "refund"})
        grade = rng.choice(["mid", "low", "high"], n)
        df = pd.DataFrame({"x": rng.normal(size=n), "level": pd.Series(grade).map({"low": 7, "mid": 9, "high": 8}), "y": grade})
        self.assertEqual(self._suspects(df), {"level"})
        price = np.exp(rng.normal(size=n))
        df = pd.DataFrame({"area": price + rng.normal(size=n), "log_price": np.log(price), "y": price})
        self.assertEqual(self._suspects(df), {"log_price"})

    def test_dates_loaded_as_text_are_dates(self):
        n = 400
        days = pd.date_range("2024-01-01", periods=n)
        base = pd.DataFrame({"x": np.random.default_rng(6).normal(size=n), "y": np.arange(n) % 2})
        for style in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y", "%m/%d/%Y", "%Y-%m"):
            with self.subTest(style=style):
                df = base.assign(day=days.strftime(style))
                p = guard.profile(df, target="y", state_dir=self.state)
                self.assertEqual((p["columns"]["day"]["kind"], p["columns"]["day"]["start"][:7]), ("datetime", "2024-01"))
                self.assertTrue(p["traits"]["has_datetime"])
                with self.assertRaises(guard.TemporalSplitRequired):
                    guard.split(df, target="y", state_dir=self.state)
        df = base.assign(day=days.strftime("%Y-%m-%d"), closed=(days + pd.Timedelta(days=9)).strftime("%Y-%m-%d"))
        p = guard.profile(df, target="y", time_col="day", state_dir=self.state)
        self.assertEqual([s["column"] for s in p["leakage_suspects"]], ["closed"])
        self.assertTrue(any("temporal" in f.name for f in guard.eda_figures(df, target="y", time_col="day", state_dir=self.state)))

    def test_other_ways_to_write_a_date(self):
        days = pd.Series(pd.date_range("2024-01-01", periods=300))
        for style in ("%d-%b-%Y", "%B %d %Y", "%b %d, %Y", "%Y%m%dT%H%M%S", "%m/%d/%y", "%d.%m.%Y", "%d-%b-%y",
                      "%d%b%Y", "%a, %d %b %Y", "%A, %B %d, %Y", "%b %Y", "%-d.%-m.%Y", "%d/%m/%Y %H:%M"):
            with self.subTest(style=style):
                self.assertTrue(guard.holds_dates(days.dt.strftime(style)))
        for cells in (["1001-02-02", "1002-03-04"], ["1.1.2000", "1.2.2001"], ["6/8/10", "8/10/12", "10/12/14", "12/14/16"], ["3 marbles 20", "10 deck 22"], ["May", "June"], ["2019-05-04"] + [f"b{i}" for i in range(99)]):
            self.assertFalse(guard.holds_dates(pd.Series(cells)), cells[:2])

    def test_split_reads_day_first_dates(self):
        n = 300
        day = pd.date_range("2024-01-01", periods=n)
        df = pd.DataFrame({"d": day.strftime("%d/%m/%Y"), "x": np.arange(n), "y": np.arange(n) % 2}).sample(frac=1, random_state=0)
        train, val, test = guard.split(df, target="y", time_col="d", state_dir=self.state)
        self.assertLess(train["x"].max(), val["x"].min())
        self.assertLess(val["x"].max(), test["x"].min())
        list(guard.selection_folds(train, state_dir=self.state) if guard.selection_plan(train, val, numeric_features=["x"], state_dir=self.state) else ())
        for style, why in (("%d/%m/%y", "two-digit years"), ("%d/%m/%Y", "day from month")):
            short = df.assign(d=pd.date_range("2024-01-01", periods=n, freq="MS").strftime(style))
            with self.assertRaisesRegex(guard.LeakageError, why):
                guard.split(short, target="y", time_col="d", state_dir=self.state)

    def test_names_of_entities(self):
        for name in ("mrn", "patient_number", "account_no", "ssn", "imei", "customer_key", "ProductKey", "CUSTID", "VIN", "InvoiceNo"):
            self.assertTrue(guard.id_name(name), name)
        for name in ("key", "musical_key", "number", "house_number", "nsaid", "PAID", "room_no_smoking", "order_number", "row_number", "song_key", "track_key"):
            self.assertFalse(guard.id_name(name), name)

    def test_only_a_date_of_birth_is_exempt(self):
        for name in ("dob", "DOB", "birth_date", "birthdate", "BirthDate", "date_of_birth", "patient_dob", "customerBirthDate", "applicant_dob",
                     "cust_dob", "birth_dt", "child_birth_date", "dob_date", "applicant_date_of_birth"):
            self.assertTrue(guard.is_birth_date(name), name)
        for name in ("childbirth_date", "birth_registered_at", "adobe_date", "birth_center_visit"):
            self.assertFalse(guard.is_birth_date(name), name)

    def test_a_blank_is_a_value_of_a_yes_or_blank_flag(self):
        df = pd.DataFrame({"coupon": np.where(np.arange(200) % 3, "yes", None), "one": 1, "empty": np.nan, "y": np.arange(200) % 2})
        self.assertEqual(guard.profile(df, target="y", state_dir=self.state)["constant_columns"], ["one", "empty"])

    def test_noise_in_a_small_table_is_not_a_leak(self):
        flagged = 0
        for seed in range(60):
            rng = np.random.default_rng(seed)
            df = pd.DataFrame({"a": rng.integers(0, 20, 30), "b": rng.normal(size=30), "c": rng.choice(list("abcdefghijkl"), 30), "y": np.arange(30) % 10 == 0})
            flagged += bool(self._suspects(df.assign(y=df["y"].astype(int))))
        self.assertEqual(flagged, 0)

    def test_a_field_filled_in_for_one_class_is_a_leak_whatever_it_says(self):
        for blank in (None, "none"):
            for positives, codes in ((10, 10), (20, 30), (300, 30)):
                for seed in range(10):
                    rng = np.random.default_rng(seed)
                    y = (np.arange(1000) < positives).astype(int)
                    reason = np.where(y == 1, [f"r{c}" for c in rng.integers(0, codes, 1000)], blank)
                    self.assertEqual(self._suspects(pd.DataFrame({"cancel_reason": reason, "x": rng.normal(size=1000), "y": y})), {"cancel_reason"})

    def test_profile_accepts_a_target_with_one_class(self):
        guard.profile(pd.DataFrame({"c": list("ab") * 50, "y": 1}), target="y", state_dir=self.state)

    def test_a_leak_does_not_depend_on_row_order_or_one_infinite_cell(self):
        rng = np.random.default_rng(9)
        grade = rng.integers(0, 3, 900)
        df = pd.DataFrame({"x": np.array([20, 0, 10])[grade] + rng.uniform(size=900), "z": rng.normal(size=900), "y": np.array(["a", "b", "c"])[grade]})
        for seed in range(6):
            self.assertEqual(self._suspects(df.sample(frac=1, random_state=seed)), {"x"})
        copy = pd.DataFrame({"x": np.arange(500.0), "y": np.arange(500.0)})
        copy.loc[7, "x"] = np.inf
        self.assertEqual(self._suspects(copy), {"x"})

    def test_text_that_only_resembles_dates(self):
        n = 300
        df = pd.DataFrame({"version": [f"{i % 9}.{i % 7}.3" for i in range(n)], "phone": [f"55-{i % 90 + 10}-{4000 + i}" for i in range(n)],
                           "span": [f"{i % 9}-{i % 5}" for i in range(n)], "y": np.arange(n) % 2})
        p = guard.profile(df, target="y", state_dir=self.state)
        self.assertFalse(p["traits"]["has_datetime"], p["columns"])

    def test_a_birth_date_is_not_the_time_of_the_row(self):
        n = 300
        born = pd.date_range("1950-01-01", periods=n, freq="30D")
        for column in (born, born.strftime("%Y-%m-%d")):
            df = pd.DataFrame({"birth_date": column, "x": np.arange(n) % 7, "y": np.arange(n) % 2})
            guard.split(df, target="y", state_dir=self.state)
            self.assertFalse(guard.profile(df, target="y", state_dir=self.state)["traits"]["has_datetime"])

    def test_a_repeated_entity_without_a_group_gets_a_warning(self):
        df = pd.DataFrame({"patient_id": np.arange(300) // 5, "x": np.arange(300) * 0.5, "y": np.arange(300) % 2})
        with self.assertWarnsRegex(UserWarning, "patient_id"):
            guard.split(df, target="y", state_dir=self.state)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            guard.split(df, target="y", group_col="patient_id", state_dir=self.state)

    def test_rows_that_cleaning_makes_equal_stay_together(self):
        n = 600
        rng = np.random.default_rng(8)
        raw = pd.DataFrame({"a": ["1", "1.0", "?", "-"] * (n // 4), "b": np.repeat(np.arange(n // 2), 2).astype(str), "y": rng.integers(0, 2, n).astype(str)})
        _, parts = guard.blind_parts(raw, "y")
        seen = [set(zip(p["a"].fillna(-1), p["b"])) for p in parts]
        self.assertFalse(seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])

    def test_traits(self):
        df = self._df()
        df["y"] = (np.arange(len(df)) % 20 == 0).astype(int)   # 5% minority
        p = guard.profile(df, target="y", time_col="admitted_at", state_dir=self.state)
        t = p["traits"]
        self.assertTrue(t["small_data"])
        self.assertTrue(t["imbalanced"])
        self.assertTrue(t["has_datetime"])
        self.assertFalse(t["has_groups"])              # entity candidates never set has_groups
        self.assertEqual(t["n_features"], 6)
        p2 = guard.profile(df, target="y", time_col="admitted_at", group_col="patient_id", state_dir=self.state)
        self.assertTrue(p2["traits"]["has_groups"])

    def test_sampling_flag(self):
        saved = guard.SAMPLE_ROWS
        guard.SAMPLE_ROWS = 300
        try:
            p = guard.profile(self._df(1000), target="y", time_col="admitted_at", state_dir=self.state)
        finally:
            guard.SAMPLE_ROWS = saved
        self.assertTrue(p["shape"]["sampled"])
        self.assertEqual(p["shape"]["sample_rows"], 300)
        self.assertEqual(p["shape"]["n_rows"], 1000)


class Figures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "ml_pipeline"
        self.md = self.state / "PIPELINE.md"

    def tearDown(self):
        self.tmp.cleanup()

    def test_eda_figures_writes_required_set_with_ledger(self):
        paths = guard.eda_figures(frame(dates=True), target="y", time_col="date", state_dir=self.state)
        names = sorted(p.name for p in paths)
        self.assertEqual(names, ["01_missingness.png", "02_correlations.png", "02_distributions.png",
                                 "02_target_balance.png", "02_temporal_coverage.png"])
        for p in paths:
            self.assertGreater(p.stat().st_size, 1024, p.name)
            self.assertIn(f"- Figure {p.name}: ", self.md.read_text())

    def test_no_temporal_figure_without_dates(self):
        names = {p.name for p in guard.eda_figures(frame(), target="y", state_dir=self.state)}
        self.assertNotIn("02_temporal_coverage.png", names)

    def test_fig_saves_and_ledgers(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        path = guard.fig(12, "ROC curve", f, "AUC 0.81 on validation, baseline 0.50.", state_dir=self.state)
        self.assertEqual(path.name, "12_roc_curve.png")
        self.assertGreater(path.stat().st_size, 1024)
        self.assertIn("- Figure 12_roc_curve.png: AUC 0.81", self.md.read_text())

    def test_fig_requires_explanation(self):
        import matplotlib.pyplot as plt
        with self.assertRaises(ValueError):
            guard.fig(4, "x", plt.figure(), "   ", state_dir=self.state)

    def test_missing_matplotlib_is_a_clear_error(self):
        import sys
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "matplotlib" or k.startswith("matplotlib.")}
        sys.modules["matplotlib"] = None  # makes `import matplotlib` raise ImportError
        try:
            with self.assertRaises(RuntimeError) as ctx:
                guard.eda_figures(frame(), target="y", state_dir=self.state)
            self.assertIn("pip install matplotlib", str(ctx.exception))
        finally:
            del sys.modules["matplotlib"]
            sys.modules.update(saved)

if __name__ == "__main__":
    unittest.main()
