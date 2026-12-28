"""One-command, bounded CSV worker for the managed controller."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import date
from functools import partial
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlpipeline_agent as agent
import mlpipeline_checks as checks
import mlpipeline_gate as gate
import mlpipeline_guard as guard
import mlpipeline_live as live
import numpy as np
import pandas as pd
from mlpipeline_checks import GATES, NOTEBOOKS, digest, read, require
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

VERSION = "1.4.0"
FAMILIES = ("linear", "boosting", "extra trees")
EXTRA = ("shallower boosting", "larger leaves")
MIN_ENTITIES = 3
PLANS = dict(
    zip(
        ("opening", "explore", "alternative"),
        (
            dict(family=name, action=name, hypothesis=h, check="Compare the contracted validation metric.")
            for name, h in zip(
                FAMILIES,
                (
                    "A regularized additive fit may generalize best.",
                    "Shallow trees can capture feature interactions.",
                    "Averaging randomized trees may lower variance.",
                ),
            )
        ),
    )
)
NOTEBOOK = """import marimo

app = marimo.App()

@app.cell
def _():
    execute, step = None, 0
    return execute, step

@app.cell
def _(execute, step):
    import marimo as mo
    from pathlib import Path
    _root = Path(__file__).parent
    if execute is not None:
        execute(step)
    _images = sorted(p for p in (_root / "figures").glob("*.png")
                     if FIRST <= int(p.name[:2]) <= LAST)
    _notes = (_root / "PIPELINE.md").read_text().splitlines()
    _items = [mo.md("## TITLE")]
    for _p in _images:
        _items.append(mo.image(src=_p, width=580))
        _items.append(mo.plain_text(next((s for s in _notes if _p.name in s), "")))
    mo.vstack(_items) if execute is None else None
    return

if __name__ == "__main__":
    app.run()
"""


def notebook(root, step):
    last = next(end for end in GATES if end >= step)
    first = max([0] + [end for end in GATES if end < step]) + 1
    path = root / NOTEBOOKS[last]
    source = NOTEBOOK.replace("FIRST", str(first)).replace("LAST", str(last))
    source = source.replace("TITLE", f"Phase {GATES[last]} · Steps {first}–{last}")
    if not path.exists():
        path.write_text(source)
    require(path.read_text() == source, "notebook changed during execution")
    # Only the fixed bundled cell definitions run. The CSV never supplies source code.
    import importlib.util

    spec = importlib.util.spec_from_file_location("ml_study_" + GATES[last], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


def columns(path, target, group, clock, drop, keep=()):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    require(
        header and len(header) == len(set(header)) and all(s.strip() and s.isprintable() for s in header),
        "need unique, printable CSV column names",
    )
    # The entity column may be kept as an input and still set the split.
    keys = [s for s in (target, group, clock, *drop, *(k for k in keep if k != group)) if s is not None]
    require(
        len(keys) == len(set(keys)) and set(keys) <= set(header),
        "target, time, group, dropped and kept columns must be distinct CSV columns",
    )
    return header


def encoded_date(values):
    """Plain numbers that are really dates: Unix seconds or milliseconds, or YYYYMMDD."""
    numbers = pd.to_numeric(guard.mask_placeholders(values), errors="coerce").dropna()
    if any(low <= numbers.median() <= high for low, high in ((6e8, 2.2e9), (6e11, 2.2e12))):
        return True
    whole = numbers[(numbers % 1 == 0) & numbers.between(19000101, 21001231)].astype(int).astype(str)
    return len(whole) == len(numbers) and pd.to_datetime(whole, format="%Y%m%d", errors="coerce").notna().all()


def is_date(name, values, keep, clock):
    """Decide from the name and the cell format. A numeric response_time is a duration, not a timestamp."""
    if guard.holds_dates(values):
        require(name not in keep, f"{name!r} holds dates, use --time or --drop instead of --keep")
        return True
    if name in keep or not re.search(r"(^|_)(date|datetime|timestamp|time|.*_at)$", name, re.I):
        return False
    if not guard.holds_numbers(values):
        return True
    duration = re.search(r"[^_]_time$", name, re.I) and not encoded_date(values)
    require(
        clock or duration,
        f"{name!r} is named like a timestamp but holds plain numbers. Convert it to ISO dates or timestamps "
        "for --time, --drop it, or --keep it if it is an ordinary measurement",
    )
    return False


def load(args):
    columns(args.csv, args.target, args.group, args.time, args.drop, args.keep)
    frame = pd.read_csv(args.csv, encoding="utf-8-sig", dtype=str)
    require(len(frame) > 0, "need at least two observed target values")
    # "?" is never a class. Other placeholders can be, for example the +/- labels of credit data.
    frame[args.target] = frame[args.target].mask(frame[args.target].str.strip().isin(["", "?"]))
    dates = [
        s
        for s in frame
        if s not in (args.target, *args.drop)
        and is_date(s, frame[s], args.keep, args.time)
        and not guard.is_birth_date(s)
    ]
    require(args.time or len(dates) <= 1, "multiple possible timestamps, specify --time and --drop")
    if not args.time and dates:
        args.time = dates[0]
    if args.time:
        col = frame[args.time]
        require(
            not pd.to_numeric(col, errors="coerce").notna().all(), "use ISO dates or timestamps for --time"
        )
        try:
            frame[args.time] = guard.read_dates(col, args.time)
        except guard.TemporalSplitRequired as exc:
            raise ValueError(f"{exc}, --drop it, or --keep it if it is an ordinary category") from exc
    return frame.drop(columns=args.drop)


YES = {"yes", "y", "true", "t", "positive", "pos", "+"}
NO = {"no", "n", "false", "f", "negative", "neg", "-"}


def positive_class(labels, requested=None):
    """The class average precision scores, and why. Sees training labels only."""
    counts = labels.value_counts()
    classes = sorted(counts.index)
    if requested is not None:
        named = [c for c in classes if str(c) == requested]
        if not named and not isinstance(classes[0], str):
            named = [c for c in classes if c == pd.to_numeric(requested, errors="coerce")]
        require(named, "--positive must name one of the target's classes")
        return named[0], "chosen by the operator"
    if not isinstance(classes[0], str):
        return classes[-1], "larger numeric label"
    said_yes = [c for c in classes if c.strip().lower() in YES]
    said_no = [c for c in classes if c.strip().lower() in NO]
    if len(said_yes) == 1:
        return said_yes[0], "affirmative label"
    if len(said_no) == 1:
        return next(c for c in classes if c not in said_no), "opposite of the negative label"
    if counts.iloc[0] == counts.iloc[-1]:
        return classes[-1], "balanced training classes, last in sorted order"
    return counts.idxmin(), "rarer class in training"


def transform(train, features):
    numbers = [
        c
        for c in features
        if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c])
    ]
    # "yes" or blank: filling the blanks would leave one value, so the encoder keeps blank as a category.
    flags = [c for c in features if train[c].nunique() == 1]
    numbers = [c for c in numbers if c not in flags]
    cats = [c for c in features if c not in numbers and c not in flags]
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    steps = [("numeric", num, numbers), ("category", cat, cats)]
    return ColumnTransformer(steps + [("flag", OneHotEncoder(handle_unknown="ignore"), flags)] if flags else steps)


class Study:
    def __init__(self, args, root, reviewer=None):
        self.args, self.root = args, root
        self.reviewer = reviewer or partial(gate.review, host=args.host)
        self.progress = None
        self.y = args.target
        self.logfile = root / "PIPELINE.md"
        self.calls, self.trials, self.steps, self.models = [], [], [], []
        self.next_trial = None
        self.summary = {}
        self.ledgers = set()
        self.source_hash = digest(args.csv)
        self.apps = {}

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    def note(self, line):
        with self.logfile.open("a") as out:
            out.write(line + "\n")

    def chart(self, step, title, values, why):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(list(values), list(values.values()), color="#3457cc")
        ax.set_title(title)
        guard.fig(step, title, fig, why, self.root)

    def inspect_data(self):
        a = self.args
        self.source = load(a)
        # A suffix alone is ambiguous ("malic_acid" and "PAID" are measurements, not IDs).
        self.ids = [c for c in self.source if guard.id_name(c)]
        # Three partitions need three entities. A two-valued code, like gender_id, is a category.
        groups = [
            c
            for c in self.ids
            if c not in [self.y, a.time, *a.drop]
            and self.source[c].duplicated().any()
            and self.source[c].nunique() >= MIN_ENTITIES
        ]
        # On a split by date, a kept entity is one the model will meet again, like a store in next month's sales.
        self.known = [c for c in groups if a.time and c in a.keep and c != a.group]
        groups = [c for c in groups if c not in self.known]
        require(
            a.group or len(groups) <= 1,
            f"{', '.join(groups)} each repeat like an ID. Name the one whose rows must stay together with --group",
        )
        guessed = groups and not a.group
        if guessed:
            a.group = groups[0]
        try:
            self.raw = guard.blind_parts(self.source, self.y, a.time, a.group, training_only=True)[1][0]
        except guard.TemporalSplitRequired as exc:
            if not guessed:
                raise
            raise ValueError(
                f"{a.group!r} values repeat over the whole period, so no date separates them. To predict later "
                f"dates for the same {a.group} values, add --keep {a.group}. To predict for new ones, --drop {a.time}"
            ) from exc
        self.unseen = {}
        if self.known:  # compares the ID columns only
            train, _, test = guard.blind_parts(self.source, self.y, a.time, a.group)[1]
            self.unseen = {c: float((~test[c].isin(train[c])).mean()) for c in self.known}
        require(self.raw[self.y].nunique() >= 2, "need at least two observed target values in training")
        guard.profile(self.raw, target=self.y, time_col=a.time, group_col=a.group, state_dir=self.root)
        p = self.profile = read(self.root, "data_profile.json")
        self.reg = p["traits"]["task"] == "regression"
        require(
            self.reg or p["target"]["n_classes"] <= 20,
            "unsupported target, use a continuous numeric target or up to 20 classes",
        )
        self.metric = (
            "mae" if self.reg else ("average_precision" if p["traits"]["task"] == "binary" else "macro_f1")
        )
        self.direction = "min" if self.reg else "max"
        self.summary.update(
            source_rows=len(self.source),
            profile_scope="training partition only",
            shape=list(self.raw.shape),
            target=self.y,
            task=p["traits"]["task"],
            nulls=int(self.raw.isna().sum().sum()),
            duplicates=int(self.raw.duplicated().sum()),
            suspects=p["leakage_suspects"],
            time=a.time,
            group=a.group,
            kinds={k: v["kind"] for k, v in p["columns"].items()},
        )
        return "Profiled only reserved training rows. " + json.dumps(self.summary)

    def explore(self):
        guard.eda_figures(self.raw, target=self.y, time_col=self.args.time, state_dir=self.root)
        self.chart(
            2,
            "Observed labels",
            {"labeled": self.source[self.y].count(), "missing": self.source[self.y].isna().sum()},
            "Rows without a target cannot contribute supervised examples.",
        )
        return "Reviewed missingness, target distribution and feature ranges. Compare a linear fit with trees."

    def contract(self):
        p, a = self.profile, self.args
        excluded = {**{name: "dropped by the operator" for name in a.drop}, **self.excluded()}
        suspects = {
            s["column"]: "Kept by the operator as known at prediction time"
            if s["column"] in a.keep
            else "Excluded from predictors"
            for s in p["leakage_suspects"]
        }
        self.features = [k for k in p["columns"] if k != self.y and k not in excluded]
        left_out = "; ".join(f"{k}: {why}" for k, why in excluded.items()) or "none"
        require(self.features, "no usable predictors after exclusions. " + left_out)
        contract = dict(
            target=self.y,
            unit=a.objective or "one labeled CSV row, original target units",
            horizon="same row at observation time"
            + (", evaluated on later dates" if a.time else "")
            + "".join(
                f", {share:.1%} of the final test rows hold {name} values not seen in training"
                if share
                else f", for {name} values already seen in training"
                for name, share in self.unseen.items()
            ),
            available_information=", ".join(self.features),
            metric=self.metric,
            direction=self.direction,
            time_col=a.time,
            group_col=a.group,
            leakage_resolutions=suspects,
        )
        if self.metric == "average_precision":
            labels = self.raw[self.y]
            self.positive, rule = positive_class(labels, a.positive)
            contract.update(positive_class=str(self.positive), positive_rule=rule)
            # The reviewer gets the rule and the share. The label itself stays on this machine.
            self.summary["scored_class"] = dict(
                rule=rule, training_share=round(float((labels == self.positive).mean()), 4)
            )
        else:
            require(a.positive is None, "--positive applies to a target with two classes")
        self.summary.update(contract=contract, features=self.features, excluded=excluded)
        self.write("contract.json", contract)
        self.chart(
            3,
            "Input contract",
            {"included": len(self.features), "excluded": len(excluded)},
            "Only inputs assumed available at prediction time enter the model.",
        )
        return (
            f"Predict {self.y} per record using {self.features}. Optimize {self.metric}. "
            + contract["unit"]
            + f". Left out · {left_out}"
        )

    def excluded(self):
        """Every column that will not be a predictor, with the reason a person needs to overrule it."""
        p, a = self.profile, self.args
        reasons = {}

        def leave(names, why):
            for name in names:
                if name is not None and name != self.y:
                    reasons.setdefault(name, why)

        leave([a.time], "sets the chronological split")
        leave(p["constant_columns"], "one value in training")
        fixed = set(reasons)
        leave([a.group], "sets the entity split")
        leave(self.ids, "named like an identifier")
        for s in p["leakage_suspects"]:
            leave([s["column"]], "possible leakage, " + s["reason"])
        for name, info in p["columns"].items():
            if info["kind"] not in ("id", "text", "categorical") or name in reasons:
                continue
            why = {"id": "almost every value is unique", "text": "free text"}.get(info["kind"])
            if name in p["high_cardinality_categoricals"]:
                why = "too many categories"
            if not why:
                continue
            values = guard.mask_placeholders(self.raw[name]).dropna()
            bad = int(pd.to_numeric(values, errors="coerce").isna().sum())
            if values.dtype == object and 0 < bad < len(values) / 2:
                why = f"mostly numbers, but {bad} training cells are not, clean them to use it"
            leave([name], why)
        leave(
            [k for k in p["columns"] if guard.is_birth_date(k) and p["columns"][k]["kind"] == "datetime"],
            "date of birth, turn it into an age to use it. If each row is a birth, pass it to --time",
        )
        leave([k for k, v in p["columns"].items() if v["kind"] == "datetime"], "timestamp")
        return {k: why for k, why in reasons.items() if k in fixed or k not in a.keep}

    def prepare(self, step):
        if step == 4:
            labels = self.raw.dropna(subset=[self.y])
            self.clean = self.source.dropna(subset=[self.y]).reset_index(drop=True)
            total = len(self.source)
            eligible = len(self.clean)
            self.summary["unlabeled_rows_removed"] = total - eligible
            self.chart(
                4,
                "Cleaning",
                {"rows": total, "labeled": eligible, "unique training": len(labels)},
                "Exclude missing outcomes and deduplicate within each reserved partition.",
            )
            return f"Rows {total} → {eligible} labeled. Training preview has {len(labels)} unique rows. Impute features in training."
        if step == 5:
            require(not self.raw.duplicated().any(), "duplicate rows")
            self.chart(
                5,
                "Row integrity",
                {"unique": len(self.raw), "duplicates": 0},
                "One row is one example. No joins or future aggregates enter this study.",
            )
            return "Verified one row per observation. No joins."
        if step == 6:
            self.train, self.val, hidden = self.partition()
            require(self.raw.equals(self.train), "training preview changed")
            require(hidden is None, "premature test exposure")
            del self.source, self.clean
            state = read(self.root, checks.GUARD)
            assigned = sum(state[k] for k in ("n_train", "n_val", "n_test"))
            require(
                assigned + state["duplicates_dropped"] + self.summary["unlabeled_rows_removed"]
                == self.summary["source_rows"],
                "partition counts do not reconcile with the source",
            )
            self.summary["split"] = {
                k: state[k] for k in ("split", "n_train", "n_val", "n_test", "duplicates_dropped")
            }
            if state["split"] in ("group", "time+group"):
                self.summary["split"].update(
                    grouping_key=state["group_col"] or "identical rows across all non-target input columns",
                    groups_spanning_partitions=0,  # checked by guard.split before returning
                )
            self.chart(
                6,
                "Partition sizes",
                {k: state["n_" + k] for k in ("train", "val", "test")},
                "Validation selects the model. The final partition stays locked.",
            )
            return json.dumps(self.summary["split"])
        if step == 7:
            self.features = [c for c in self.features if self.train[c].nunique(dropna=False) > 1]
            require(self.features, "all predictors are constant or missing in training")
            self.summary["features"] = self.features
            self.chart(
                7,
                "Training features",
                {"varying": len(self.features)},
                "Only predictors with variation in training remain.",
            )
            return "Training-only feature screen retained " + str(self.features)
        self.pre = transform(self.train, self.features)
        if not self.reg:
            self.classes = np.unique(self.train[self.y])
            require(
                len(self.classes) == self.profile["target"]["n_classes"]
                and set(self.val[self.y]) == set(self.classes),
                "need all classes in training and validation",
            )
            if self.metric == "average_precision":
                self.pos = int(np.flatnonzero(self.classes == self.positive)[0])
        self.summary["preprocessing"] = (
            "Median and scaling, modal and one-hot categories. Fit inside each training pipeline."
        )
        self.chart(
            8,
            "Training-only preprocessing",
            {"training rows": len(self.train)},
            "Each model fits its own imputer and encoder on the training partition.",
        )
        self.note(
            "\nModel rationale:\n- traits: "
            + json.dumps(self.profile["traits"])
            + "\n- baseline: dummy and regularized linear fit\n- candidates: shallow boosting and a bounded tree portfolio with fold-local transformations"
            "\n- ruled out: neural nets and broad tuning exceed this fixed budget\n- metric: "
            + self.metric
        )
        return self.summary["preprocessing"]

    def partition(self):
        return guard.split(
            self.clean,
            target=self.y,
            time_col=self.args.time,
            group_col=self.args.group,
            state_dir=self.root,
            seed=17,
            blind=True,
        )

    def metric_fn(self, truth, pred):
        if self.reg:
            return float(metrics.mean_absolute_error(truth, pred))
        if self.metric == "average_precision":
            binary = np.asarray(truth) == self.positive
            require(binary.any() and not binary.all(), "average precision requires both classes")
            return float(metrics.average_precision_score(binary, pred))
        return float(metrics.f1_score(truth, pred, labels=self.classes, average="macro", zero_division=0))

    def predict(self, model, data):
        X = data[self.features]
        return (
            model.predict_proba(X)[:, self.pos] if self.metric == "average_precision" else model.predict(X)
        )

    def fit(self, family):
        if family == "portfolio":
            from mlpipeline_search import search

            pipeline, info = search(self)
            self.summary["search"] = info
            self.write("search.json", info)
            return pipeline, self.metric_fn(self.val[self.y], self.predict(pipeline, self.val))
        if family == "dummy":
            model = DummyRegressor(strategy="median") if self.reg else DummyClassifier(strategy="prior")
        elif family == "linear":
            model = Ridge(alpha=1, solver="lsqr") if self.reg else LogisticRegression(max_iter=1000)
        elif "boosting" in family:
            cls = GradientBoostingRegressor if self.reg else GradientBoostingClassifier
            model = cls(n_estimators=40, max_depth=1 if family in EXTRA else 2, random_state=17)
        else:
            cls = ExtraTreesRegressor if self.reg else ExtraTreesClassifier
            model = cls(
                n_estimators=48, min_samples_leaf=5 if family in EXTRA else 2, random_state=17, n_jobs=1
            )
        from sklearn.base import clone

        pipeline = make_pipeline(clone(self.pre), model)
        pipeline.fit(self.train[self.features], self.train[self.y])
        score = self.metric_fn(self.val[self.y], self.predict(pipeline, self.val))
        return pipeline, score

    def experiment(self, step):
        base = dict(metric=self.metric, split="validation")
        if step == 9:
            _, dummy = self.fit("dummy")
            self.linear, simple = self.fit("linear")
            self.summary["baseline"] = dict(**base, dummy=dummy, simple=simple)
            self.write("baseline.json", self.summary["baseline"])
            self.chart(
                9,
                "Validation baselines",
                {"dummy": dummy, "linear": simple},
                "The linear baseline is eligible to win. Compare both with tree models.",
            )
            return json.dumps(self.summary["baseline"])
        if step == 10:
            self.family = FAMILIES[len(self.trials)] if len(self.trials) < 3 else self.next_trial
            if self.family == "extra trees" and self.args.mode != "fast":
                self.family = "portfolio"
            require(self.family in (*FAMILIES, *EXTRA, "portfolio"), "invalid experiment")
            if self.family == "linear":
                self.model, self.score = self.linear, self.summary["baseline"]["simple"]
            else:
                self.model, self.score = self.fit(self.family)
            self.chart(
                10,
                "Fit " + self.family,
                {"train": len(self.train), "validation": len(self.val)},
                f"{self.family} used training rows only. Validation supplies the comparison.",
            )
            return f"{self.family} scored {self.score:.6g} on validation. " + (
                str(self.summary["search"]["selected"])
                if self.family == "portfolio"
                else str(self.model.steps[-1][1])
            )
        if step == 11:
            if self.family == "portfolio":
                info = self.summary["search"]
                self.chart(
                    11,
                    "Training fold search",
                    {
                        "folds": info["fold_count"],
                        "complete trials": len(info["trials"]),
                        "stops": len(info["stops"]),
                    },
                    "Only training folds determine tree settings, blend and calibration.",
                )
                return f"Training-fold selection {info['selected']}, temperature {info['temperature']}. See search.json."
            self.chart(
                11,
                "Budget " + self.family,
                {"trials used": len(self.trials) + 1, "cap": self.args.experiments},
                "Settings are fixed in advance. Only a reviewed fourth trial can change tree complexity.",
            )
            return "Fixed hyperparameters. No holdout tuning."
        result = dict(
            **base,
            family=self.family,
            score=self.score,
            description=str(self.summary["search"]["selected"])
            if self.family == "portfolio"
            else str(self.model.steps[-1][1]),
        )
        self.write("validation.json", result)
        joblib.dump(self.model, self.root / "candidate.bin", compress=3)
        self.trials.append(result)
        self.models.append(self.model)
        self.summary["validation"] = self.trials
        self.diagnostics()
        return json.dumps(result)

    def diagnostics(self):
        y = self.val[self.y]
        pred = self.model.predict(self.val[self.features])
        if self.reg:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.scatter(pred, y - pred, s=12)
            ax.axhline(0, color="gray")
            ax.set(xlabel="Prediction", ylabel="Observed minus predicted")
            note = "Positive residuals show underestimation. Check whether errors concentrate at high predictions."
        else:
            from sklearn.preprocessing import label_binarize

            probs = self.model.predict_proba(self.val[self.features])
            truth = label_binarize(y, classes=self.classes)
            if len(self.classes) == 2:
                probs = probs[:, 1:]
            fig, ax = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
            metrics.ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax[0], colorbar=False)
            metrics.RocCurveDisplay.from_predictions(truth.ravel(), probs.ravel(), ax=ax[1])
            metrics.PrecisionRecallDisplay.from_predictions(truth.ravel(), probs.ravel(), ax=ax[2])
            note = "Validation confusion and pooled ROC and precision-recall curves show class errors across thresholds."
        guard.fig(12, self.family, fig, note, self.root)

    def finish(self, step):
        if step == 13:
            run = read(self.root, agent.WORKFLOW)
            self.best = self.models[run["best"]["number"] - 1]
            self.retained = self.root / run["best"]["path"]
            require(digest(self.retained) == run["best"]["digest"], "invalid selected model")
            y = self.val[self.y].to_numpy()
            X = self.val[self.features]
            pred = self.best.predict(X)
            if self.reg:
                err = pred - y
                top = y >= np.quantile(y, 0.75)
                bars = {
                    "overall": float(np.mean(abs(err))),
                    "upper quarter": float(np.mean(abs(err[top]))),
                }
                report = (
                    f"Worst absolute error {max(abs(err)):.4g}. Mean signed error {err.mean():.4g}, "
                    f"upper-quarter bias {err[top].mean():.4g}. Check shrinkage at the extremes."
                )
            else:
                probs = self.best.predict_proba(X)
                misses = pred != y
                bars = {f"class {i + 1}": float(misses[y == c].mean()) for i, c in enumerate(self.classes)}
                report = (
                    f"Misclassified {int(misses.sum())} of {len(y)} validation examples. "
                    f"Confidence minus accuracy {probs.max(axis=1).mean() - 1 + misses.mean():.4g}. "
                    "Check minority-class overlap on new examples."
                )
            if (run["best"]["score"] - self.summary["baseline"]["dummy"]) * (1 if self.reg else -1) >= 0:
                report += " No improvement over the dummy baseline on validation. Investigate before use."
            best, dummy = run["best"]["score"], self.summary["baseline"]["dummy"]
            if (best <= 0.001 * dummy) if self.reg else (best >= 0.999):
                report += (
                    " This validation score is almost perfect. Check that no input is recorded after the outcome "
                    "or computed from it."
                )
            self.chart(13, "Validation errors", bars, report)
            from mlpipeline_search import uncertainty

            from mlpipeline_ops import reference

            # Everything serving needs is built here, so a failure cannot follow the single holdout attempt.
            self.reference = reference(self)
            self.summary["uncertainty"] = uncertainty(self)
            self.write("uncertainty.json", self.summary["uncertainty"])
            self.summary.update(selected=run["best"]["family"], errors=report, slices=bars)
            (self.root / "errors.md").write_text(report + "\n" + str(bars))
            return report
        if step == 14:
            require(digest(self.args.csv) == self.source_hash, "input changed during the study")
            self.clean = load(self.args).dropna(subset=[self.y]).reset_index(drop=True)
            _, _, test = self.partition()
            del self.clean

            def metric(y, pred):
                return self.metric_fn(y, pred)

            metric.__name__ = self.metric
            self.summary["holdout"] = guard.final_test(
                lambda X: self.predict(self.best, X),
                test,
                target=self.y,
                metric_fn=metric,
                state_dir=self.root,
                pipeline_md=self.logfile,
            )
            return f"Final {self.metric} {self.summary['holdout']:.6g}. One locked evaluation."
        if step == 15:
            self.write("reference.json", self.reference)
            require(
                np.array_equal(
                    self.predict(joblib.load(self.retained), self.val), self.predict(self.best, self.val)
                ),
                "saved model does not reproduce predictions",
            )
            self.write(
                "inference.json",
                dict(
                    columns=self.features,
                    model=str(self.retained.relative_to(self.root)),
                    positive_class=str(self.positive) if self.metric == "average_precision" else None,
                ),
            )
            return "Reloaded the selected preprocessing and model pipeline. Validation predictions matched. No deployment."
        report = (
            f"Monitor null rates, input ranges and prediction drift. Check {self.metric} as labels arrive. "
            "If the metric worsens by 10% relative to validation on two consecutive batches, "
            "restart at step 1 with a new future holdout."
        )
        (self.root / "monitoring.md").write_text(report)
        self.summary["monitoring"] = report
        return report

    def execute(self, step):
        if step < 4:
            msg = (self.inspect_data, self.explore, self.contract)[step - 1]()
        elif step <= 8:
            msg = self.prepare(step)
        elif step <= 12:
            msg = self.experiment(step)
        else:
            msg = self.finish(step)
        self.steps.append(dict(step=step, result=msg))
        self.note(f"- [x] {step:02} {agent.TITLES[step]} — {' '.join(msg.split())}")

    def ask(self, role, step, actions, timeout):
        require(len(self.calls) < self.args.max_calls, "AI call budget exhausted")
        evidence = dict(self.summary)
        # Keep the original study.json schema, but never present training shape as the full CSV.
        evidence["training_profile"] = {
            key: evidence.pop(key) for key in ("shape", "nulls", "duplicates", "kinds", "suspects")
        }
        evidence["contract"] = {k: v for k, v in evidence["contract"].items() if k != "positive_class"}
        data = dict(
            role=role,
            step=step,
            gate=GATES.get(step),
            evidence=evidence,
            recent=self.steps[-4:],
            options=list(actions),
        )
        try:
            if self.progress:
                self.progress(step)
            answer = self.reviewer(data, actions, timeout)
        except (Exception, KeyboardInterrupt) as exc:
            self.calls.append(dict(role=role, step=step, decision="ERROR", reason=type(exc).__name__))
            self.write("ai.json", self.calls)
            raise
        self.calls.append(dict(role=role, step=step, **answer))
        self.write("ai.json", self.calls)
        return answer

    def __call__(self, project, role, ctx, timeout):
        step = ctx["step"]
        if role == "planner":
            if self.args.mode == "fast":
                return PLANS
            return {
                **PLANS,
                "alternative": dict(
                    family="portfolio",
                    action="portfolio",
                    hypothesis="Training-fold screening may identify better boosters or a useful blend.",
                    check="Compare the contracted validation metric.",
                ),
            }
        if role == "scientist":
            end = next(n for n in GATES if n >= step)
            if end not in self.apps:
                self.apps[end] = notebook(self.root, step)
            self.apps[end].run(defs={"step": step, "execute": self.execute})
            msg = self.steps[-1]["result"]
            answers = [dict(id=i["id"], outcome="inconclusive", evidence=msg) for i in ctx["due_insights"]]
            return dict(
                status="DONE", summary=msg, evidence=NOTEBOOKS[end], insight=None, resolutions=answers
            )
        if step not in GATES or (step == 12 and len(self.trials) < 3):
            return dict(
                decision="PASS", reason="Local checks complete. AI audit at phase boundary.", insight=None
            )
        actions = EXTRA if step == 12 and len(self.trials) < self.args.experiments else ()
        answer = self.ask(role, step, actions, timeout)
        verdict, reason = answer["decision"], answer["reason"]
        if verdict in actions:
            self.next_trial = verdict
            return dict(
                decision="EXPERIMENT",
                reason=reason,
                insight=dict(
                    target_step=10,
                    hypothesis=verdict,
                    check="Compare validation against the incumbent.",
                    evidence=reason,
                ),
            )
        return dict(decision="PASS" if verdict == "PASS" else "ESCALATE", reason=reason, insight=None)

    def publish(self, run, start, active=None):
        usage = dict(
            host=self.args.host,
            active_step=active,
            completed_steps=sorted({s["step"] for s in self.steps}),
            status=run["status"],
            reason=run["reason"],
            ai_calls=len(self.calls),
            seconds=round(time.monotonic() - start, 3),
            controller_dispatches=run["calls"],
            gates=list(run["gates"]),
            input_sha256=self.source_hash,
            **self.summary,
        )
        self.write("study.json", usage)
        agent.report(self.root, run)
        live.render(self, usage, agent.TITLES, active)


def run_study(args, worker=Study, checkpoint=None):
    start = time.monotonic()
    args.csv = args.csv.expanduser().resolve(strict=True)
    columns(args.csv, args.target, args.group, args.time, args.drop, args.keep)
    require(
        args.max_calls >= args.experiments + 1 and args.timeout > 0,
        "need budget for every gate and positive timeout",
    )
    project = args.output or args.csv.with_name(args.csv.stem + "-study")
    project = project.expanduser().absolute()
    project.mkdir(parents=True, exist_ok=False)
    root = project / "ml_pipeline"
    objective = "Predict " + args.target + ". " + (args.objective or "Estimate from same-row predictors.")
    run = agent.start(root, objective, "autonomous", strategy="planned", experiments=args.experiments)
    run.update(worker="csv", max_ai_calls=args.max_calls)
    study = worker(args, root)
    study.note(f"\nFour gates delegated to AI via {args.host}. All 16 steps tracked below.")
    run["host"] = args.host
    print("Study folder", root, flush=True)
    print(f"Live report: {(root / 'index.html').as_uri()}", flush=True)
    study.progress = lambda step: study.publish(run, start, step)
    while run["status"] == "running":
        step = run["step"]
        print(f"{step:02} {agent.TITLES[step]} · {len(study.calls)} AI calls", flush=True)
        try:
            study.progress(step)
            agent.tick(root, run, study, args.timeout)
            if step == 3:
                for name, why in study.summary.get("excluded", {}).items():
                    print(f"Left out {name} · {why}", flush=True)
            if run["step"] == step and run["status"] == "running":
                agent.pause(run, run["reason"] or "Step verification failed")
            if gate_id := GATES.get(step):
                if gate_id in run["gates"] and gate_id not in study.ledgers:
                    study.note(f"- Gate {gate_id}: approved {date.today().isoformat()}")
                    study.ledgers.add(gate_id)
                    print("AI approved Gate", gate_id, flush=True)
                    agent.save(root, run)
                    if checkpoint:
                        checkpoint(root, gate_id)
        except (Exception, KeyboardInterrupt) as exc:
            agent.pause(run, f"{type(exc).__name__}: {exc}")
        run["ai_calls"] = len(study.calls)
        agent.save(root, run)
        if run["status"] != "running":
            study.publish(run, start)
    if run["status"] == "complete":
        print(
            f"{study.summary['selected']} · test {study.metric} {study.summary['holdout']:.6g} · "
            f"{len(study.calls)} AI calls · {time.monotonic() - start:.1f} s"
        )
    print(f"{run['status']} · {run['reason']} · {root / 'index.html'}", flush=True)
    return int(run["status"] != "complete")


def request(sentence):
    """The host handles free-form language. Also accept a small, unambiguous CLI grammar."""
    match = re.fullmatch(
        r"""(?:please +)?(?:predict|estimate|classify) +("[^"]+"|'[^']+'|[\w.-]+) +(?:from|using|in) +("[^"]+\.csv"|'[^']+\.csv'|[^\s"']+\.csv)\.?""",
        sentence.strip(), re.I,
    )
    require(match, 'Use ask "Predict price from houses.csv" or run FILE --target COLUMN')
    target, path = (s[1:-1] if s.startswith(("'", '"')) else s for s in match.groups())
    return Path(path), target


def parse(argv=None):
    p = argparse.ArgumentParser(
        prog="ml-pipeline", description="Autonomous CSV study with four independent AI gate reviews."
    )
    p.epilog = (
        "For completed, trusted studies see ml-pipeline monitor --help and ml-pipeline serve --help."
    )
    p.add_argument("--version", action="version", version=VERSION)
    p.add_argument("action", choices=["run", "ask", "doctor"])
    p.add_argument("input", nargs="?", help='CSV file or "Predict price from houses.csv"')
    p.add_argument("--host", choices=gate.HOSTS, default="codex", help="native gate reviewer (default codex)")
    p.add_argument("--target")
    p.add_argument("--time", help="chronological split on ISO timestamps")
    p.add_argument("--group", help="keep repeated entities together")
    p.add_argument("--drop", action="append", default=[], help="exclude unavailable inputs, repeatable")
    p.add_argument(
        "--keep",
        action="append",
        default=[],
        help="use a column the automatic screen would leave out, repeatable. Only for values known at prediction time",
    )
    p.add_argument("--positive", help="class that average precision scores, for a target with two classes")
    p.add_argument("--objective", help="describe the prediction unit and observation context")
    p.add_argument("--output", type=Path, help="new study directory (default beside the CSV)")
    p.add_argument(
        "--experiments",
        type=int,
        choices=(3, 4),
        default=3,
        help="allow a fourth AI-directed trial with 4",
    )
    p.add_argument(
        "--mode",
        choices=("fast", "balanced", "best"),
        default="balanced",
        help="fixed, 3-fold, or 5-fold search",
    )
    p.add_argument("--threads", type=int, default=1, help="portfolio threads per fit")
    p.add_argument("--seconds", type=float, help="soft portfolio search budget, checked between fits")
    p.add_argument("--max-calls", type=int, default=5, help="hard AI call cap")
    p.add_argument("--timeout", type=int, default=180, help="seconds per AI call")
    args = p.parse_args(argv)
    if args.action == "doctor":
        if args.input or args.target:
            p.error("doctor takes no input")
    elif args.action == "ask":
        if not args.input or args.target:
            p.error("ask needs one sentence and no separate --target")
        args.csv, args.target = request(args.input)
    else:
        if not args.input or not args.target:
            p.error("run requires a CSV path and --target")
        args.csv = Path(args.input)
    if not 1 <= args.threads <= 64 or (args.seconds is not None and not 0 < args.seconds <= 86400):
        p.error("threads must be 1..64, seconds must be positive and at most 86400")
    return args


def main():
    try:
        if sys.argv[1:2] in (["monitor"], ["serve"]):
            from mlpipeline_ops import main as ops

            return ops(sys.argv[1:])
        args = parse()
        gate.doctor(args.host)
        if args.action == "doctor":
            print(f"ML Pipeline {VERSION} · Python {sys.version.split()[0]} · runtime ready")
            return 0
        return run_study(args)
    except (ValueError, OSError) as exc:
        sys.exit(f"ml-pipeline: {exc}")


if __name__ == "__main__":
    sys.exit(main())
