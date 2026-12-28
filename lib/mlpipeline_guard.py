"""Runtime guard for the ml-pipeline skill: a leakage-safe split and a single-use test set.

Copy this file into your project as ``ml_pipeline/guard.py`` (the skill tells the agent where the
canonical copy lives). Requires pandas and numpy, nothing else.

    train, val, test = guard.split(df, target="y", time_col="date")          # step 6
    ...
    score = guard.final_test(model.predict, test, target="y", metric_fn=acc)  # step 14

``split`` drops exact duplicates, refuses a random split when a datetime column is present,
keeps whole groups together when asked, checks that no row lands in two splits, and freezes a
fingerprint of the test set in ``ml_pipeline/.guard_state.json``. ``final_test`` is the only
sanctioned way to touch that test set, and it works once.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

STATE_FILE = ".guard_state.json"
RECEIPT = ".test_used.json"
WORKFLOW = "workflow.json"
STRATIFY_MAX_CLASSES = 20


class LeakageError(RuntimeError):
    """The pipeline tried to do something the discipline forbids."""


class TemporalSplitRequired(LeakageError):
    """The frame has a datetime column but no time_col was given."""


class OverlapLeakage(LeakageError):
    """Identical rows appear in more than one split."""


# Cells that mean "no value" in an otherwise numeric column. pandas already reads NA, N/A, null and None.
PLACEHOLDERS = frozenset({"", "?", "-", "--", "---", ".", "..", "*", "unknown", "missing", "not available"})


def mask_placeholders(series: pd.Series) -> pd.Series:
    """Turn placeholder text into missing values. Only meaningful for a column that otherwise holds numbers."""
    if series.dtype != object:
        return series
    found = [v for v in series.dropna().unique() if isinstance(v, str) and v.strip().lower() in PLACEHOLDERS]
    return series.mask(series.isin(found)) if found else series


def holds_numbers(series: pd.Series) -> bool:
    """Every cell is a number, missing, or a placeholder, and at least one is a number."""
    values = mask_placeholders(series).dropna()
    return bool(len(values)) and bool(pd.to_numeric(values, errors="coerce").notna().all())


def numbers_or_text(series: pd.Series) -> pd.Series:
    """The column as floats when it holds numbers, otherwise unchanged."""
    return pd.to_numeric(mask_placeholders(series)).astype(float) if holds_numbers(series) else series


def finite_numbers(series: pd.Series) -> pd.Series:
    """Cells as floats. Text and infinities, which no model here can use, become missing."""
    return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


_YEAR, _MONTH = r"(?:1[89]|2[01])\d\d", r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_WEEKDAY = r"(?:(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*[, ]+)?"
# pd.read_csv leaves dates as text.
_DATE_TEXT = re.compile(_WEEKDAY + "(?:" + "|".join((
    rf"{_YEAR}[-/.]\d{{1,2}}[-/.]\d{{1,2}}(?!\d)", rf"{_YEAR}-(?:0[1-9]|1[0-2])$", rf"{_YEAR}[01]\d[0-3]\dT\d{{4}}",
    rf"\d{{1,2}}([-/.])\d{{1,2}}\1{_YEAR}(?!\d)", r"\d{1,2}/\d{1,2}/\d\d(?!\d)",
    rf"\d{{1,2}}[-/. ]*{_MONTH}[-/., ]*(?:{_YEAR}|\d\d)(?!\d)", rf"{_MONTH}[-/., ]+\d{{1,2}}[ ,]+{_YEAR}", rf"{_MONTH}[-/., ]+{_YEAR}$")) + ")", re.I)
_SHORT_YEAR = re.compile(r"\s*\d{1,2}[-/.]\d{1,2}[-/.]\d\d(?!\d)")
_BIRTH = re.compile(r"(?:.*_)?(?:dob|birth_?da(?:te|y)|birth_?dt|date_of_birth)(?:_date)?")


def day_first(series: pd.Series) -> bool | None:
    """Whether 03/04/2024 means 3 April in this column. None when its cells do not settle that."""
    parts = series.dropna().astype(str).str.extract(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{4}").astype(float)
    first, second = (bool((parts[i] > 12).any()) for i in (0, 1))
    return None if first == second else first


def to_dates(series: pd.Series) -> pd.Series:
    """Timestamps without a zone. Cells that cannot be read become missing."""
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = pd.to_datetime(series.astype(str).str.strip().where(series.notna()), errors="coerce", utc=True,
                                format="mixed", dayfirst=bool(day_first(series)))
    return series if series.dt.tz is None else series.dt.tz_convert(None)


def read_dates(series: pd.Series, name: str) -> pd.Series:
    """The timestamps that order a split. Stops rather than guess, since a misread date moves its row across the cut."""
    if pd.api.types.is_datetime64_any_dtype(series):
        dates = series
    else:
        text = series.dropna().astype(str)
        if text.str.match(_SHORT_YEAR).any():
            raise TemporalSplitRequired(f"{name!r} has two-digit years. Write its dates as YYYY-MM-DD")
        if text.str.match(r"\s*\d{1,2}[-/.]\d{1,2}[-/.]\d{4}").any() and day_first(series) is None:
            raise TemporalSplitRequired(f"cannot tell day from month in {name!r}. Write its dates as YYYY-MM-DD")
        dates = to_dates(series)
        if (dates.isna() & series.notna()).any():
            raise TemporalSplitRequired(f"cannot read {name!r} as dates. Write them as YYYY-MM-DD")
    if dates.isna().any():
        raise TemporalSplitRequired(f"missing timestamps in {name!r} must be resolved before splitting")
    return dates


def _merely_resembles_dates(cells: pd.Series) -> bool:
    """12/14/16 can be a size and 1.1.2000 a version. Real dates in those forms show many values, or a day above 12."""
    if cells.str.match(_SHORT_YEAR).all():
        return len(cells) < 20
    return bool(cells.str.match(r"\d{1,2}\.\d{1,2}\.\d{4}").all()) and not cells.str.match(r"\d\d\.\d\d\.").all() and day_first(cells) is None


def holds_dates(series: pd.Series) -> bool:
    """A datetime column, or a text column in which most cells are dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    cells = pd.Series(mask_placeholders(series).dropna().unique()[:1000]).astype(str).str.strip()
    found = cells[cells.str.match(_DATE_TEXT)] if len(cells) else cells
    return len(found) * 2 > len(cells) and not _merely_resembles_dates(found) and bool(to_dates(found).notna().mean() > 0.9)


def is_birth_date(name) -> bool:
    """A date of birth describes the person. It does not say when the row was observed."""
    return bool(_BIRTH.fullmatch("_".join(_words(name))))


def _row_hashes(df: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(df, index=False).to_numpy()


def _fingerprint(df: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for value in np.sort(_row_hashes(df)):
        digest.update(int(value).to_bytes(8, "little", signed=False))
    return digest.hexdigest()


def check_no_overlap(*frames: pd.DataFrame) -> None:
    """Raise OverlapLeakage if any identical row appears in two different frames."""
    hash_sets = [set(_row_hashes(frame).tolist()) for frame in frames]
    for i in range(len(hash_sets)):
        for j in range(i + 1, len(hash_sets)):
            common = hash_sets[i] & hash_sets[j]
            if common:
                raise OverlapLeakage(
                    f"{len(common)} identical row(s) appear in both split {i} and split {j}; "
                    "deduplicate before splitting"
                )


def _datetime_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if holds_dates(df[c]) and not is_birth_date(c)]


def _time_indices(df, time_col, n_train, n_val, group_col):
    """Only cut between timestamps where no entity spans the boundary."""
    values = df[time_col]
    if not pd.api.types.is_numeric_dtype(values):
        values = pd.to_datetime(values, errors="raise", utc=True)
    if values.isna().any():
        raise TemporalSplitRequired("missing timestamps must be resolved before splitting")
    ordered = values.sort_values(kind="mergesort")
    order = ordered.index.to_numpy()
    legal = ordered.ne(ordered.shift(-1)).to_numpy(dtype=bool)
    positions = np.arange(len(df))
    if group_col is not None:
        groups = df.loc[order, group_col].reset_index(drop=True)
        last = pd.Series(positions).groupby(groups, observed=True).transform("max")
        legal = legal & (last.cummax().to_numpy() == positions)
    cuts = np.flatnonzero(legal[:-1]) + 1
    if len(cuts) < (2 if n_val else 1):
        raise TemporalSplitRequired(
            "No nonempty chronological split keeps timestamps and requested groups intact. "
            "Review the prediction population and split contract.")
    candidates = cuts[:-1] if n_val else cuts
    left = candidates[np.argmin(abs(candidates - n_train))]
    right = left
    if n_val:
        remaining = cuts[cuts > left]
        right = remaining[np.argmin(abs(remaining - (n_train + n_val)))]
    return order[:left], order[left:right], order[right:]


def _save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    os.replace(stream.name, path)


def _workflow(directory):
    path = directory / WORKFLOW
    if not path.exists():
        return None
    run = json.loads(path.read_text())
    if not isinstance(run, dict) or run.get("mode") not in ("supervised", "autonomous"):
        raise LeakageError("invalid agent workflow")
    return run


def _testing(run):
    return (run["step"] == 14 and run["status"] == "running"
            and all(g in run["gates"] for g in "ABC") and bool(run["frozen"]))


def _check_frozen(run, directory):
    if not _testing(run):
        raise LeakageError("the agent must freeze the reviewed solution before step 14")
    for name, expected in run["frozen"]["files"].items():
        h = hashlib.sha256()
        with (directory / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise TestSetTampered("frozen evidence changed before holdout access")


def _group_indices(df, group_col, n_test, n_val, rng):
    groups = df[group_col].unique()
    rng.shuffle(groups)
    counts = df[group_col].value_counts()
    test_groups, val_groups, seen = set(), set(), 0
    for group in groups:
        if seen < n_test:
            test_groups.add(group)
        elif seen < n_test + n_val:
            val_groups.add(group)
        else:
            break
        seen += int(counts[group])
    in_test = df[group_col].isin(test_groups).to_numpy()
    in_val = df[group_col].isin(val_groups).to_numpy()
    return np.flatnonzero(~in_test & ~in_val), np.flatnonzero(in_val), np.flatnonzero(in_test)


def _stratified_indices(df, target, test_size, val_size, rng):
    train, val, test = [], [], []
    for positions in df.groupby(target, sort=False).indices.values():
        perm = rng.permutation(positions)
        k_test = int(round(len(perm) * test_size))
        k_val = int(round(len(perm) * val_size))
        test.extend(perm[:k_test])
        val.extend(perm[k_test:k_test + k_val])
        train.extend(perm[k_test + k_val:])
    return np.array(train, dtype=int), np.array(val, dtype=int), np.array(test, dtype=int)


def _comparable(series: pd.Series) -> pd.Series:
    """Cells as cleaning will leave them, so that "1" equals "1.0" and "?" equals "-" in a column of numbers."""
    if series.dtype != object:
        return series
    numbers = finite_numbers(series)
    return numbers if numbers.notna().sum() * 2 > mask_placeholders(series).notna().sum() else series


def blind_parts(frame, target, time_col=None, group_col=None, seed=17, test_size=.2, val_size=.2, training_only=False):
    """Reserve rows without using observed label values. Infer types on the training partition."""
    df = frame.dropna(subset=[target]).reset_index(drop=True)
    n = len(df)
    nt, nv = round(n * test_size), round(n * val_size)
    rng = np.random.default_rng(seed)
    if group_col and df[group_col].isna().any():
        raise LeakageError("resolve missing group IDs before splitting")
    if time_col:
        kind = "time+group" if group_col else "time"
        indices = _time_indices(df, time_col, n - nt - nv, nv, group_col)
    elif group_col:
        kind = "group"
        indices = _group_indices(df, group_col, nt, nv, rng)
    else:
        # Treat equal observations as a unit even if their outcomes disagree.
        keys = pd.util.hash_pandas_object(df.drop(columns=target).apply(_comparable), index=False)
        if keys.duplicated().any():
            kind = "group"
            indices = _group_indices(keys.to_frame("key"), "key", nt, nv, rng)
        else:
            perm = rng.permutation(n)
            kind = "random"
            indices = perm[nt+nv:], perm[nt:nt+nv], perm[:nt]
    if training_only:
        indices = indices[:1]
    parts = [df.iloc[np.sort(i)].copy() for i in indices]
    if not len(parts[0]):
        raise LeakageError("empty training partition")
    for col in df:
        if col in (group_col, time_col) or df[col].dtype != object:
            continue
        if holds_numbers(parts[0][col]):
            for part in parts:
                part[col] = finite_numbers(part[col])
            # Stop here rather than after the single holdout attempt has been spent.
            if col == target and any(part[col].isna().any() for part in parts):
                raise LeakageError("the target mixes numbers with other text, clean those labels before splitting")
    return kind, [part.drop_duplicates().reset_index(drop=True) for part in parts]


def split(
    df: pd.DataFrame,
    *,
    target: str,
    time_col: str | None = None,
    group_col: str | None = None,
    test_size: float = 0.2,
    val_size: float = 0.2,
    seed: int = 0,
    blind: bool = False,
    state_dir: str | Path = "ml_pipeline",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Split into (train, val, test) the way the pipeline's step 6 requires, and freeze the test set."""
    if not (0 < test_size < 1 and 0 <= val_size < 1 and test_size + val_size < 1):
        raise ValueError("test_size and val_size must be in (0, 1) and sum to less than 1")
    if target not in df.columns:
        raise KeyError(f"target column {target!r} not in frame")
    if df[target].isna().any():
        raise LeakageError("resolve missing labels before splitting")
    if group_col is not None and df[group_col].isna().any():
        raise LeakageError("resolve missing group IDs before splitting")
    if time_col is None and (dt_cols := _datetime_columns(df)):
        raise TemporalSplitRequired(
            f"datetime column(s) {dt_cols} present: pass time_col=... so the split is chronological, "
            "or drop a date that does not say when the row was observed"
        )
    if not blind and time_col is None and group_col is None:
        repeated = [c for c in df if c != target and id_name(c) and df[c].nunique() > 2 and df[c].duplicated().any()]
        if repeated:
            warnings.warn(f"{repeated} repeat across rows, so one entity can land in both train and test. "
                          "Pass group_col=... unless new rows will come from the same entities", stacklevel=2)

    if time_col is not None and not pd.api.types.is_numeric_dtype(df[time_col]):
        df = df.assign(**{time_col: read_dates(df[time_col], time_col)})
    before = len(df)
    if blind:
        kind, (train, val, test) = blind_parts(df, target, time_col, group_col, seed, test_size, val_size)
        dropped = before - len(train) - len(val) - len(test)
    else:
        df = df.drop_duplicates().reset_index(drop=True)
        dropped = before - len(df)
        n = len(df)
        n_test, n_val = int(round(n * test_size)), int(round(n * val_size))
        n_train = n - n_val - n_test
        rng = np.random.default_rng(seed)

        if time_col is not None:
            kind = "time+group" if group_col is not None else "time"
            parts = _time_indices(df, time_col, n_train, n_val, group_col)
        elif group_col is not None:
            kind, parts = "group", _group_indices(df, group_col, n_test, n_val, rng)
        elif df[target].nunique() <= STRATIFY_MAX_CLASSES:
            kind, parts = "stratified", _stratified_indices(df, target, test_size, val_size, rng)
        else:
            perm = rng.permutation(n)
            kind, parts = "random", (perm[n_test + n_val:], perm[n_test:n_test + n_val], perm[:n_test])

        train, val, test = (df.iloc[np.sort(idx)].reset_index(drop=True) for idx in parts)
    if not len(train) or not len(test) or (val_size and not len(val)):
        raise LeakageError("empty split, review sample counts and split strategy")
    check_no_overlap(train, val, test)
    # Verify the actual partitions after normalization. Equal predictors must
    # stay together even when labels differ and no entity ID was supplied.
    if blind and time_col is None and group_col is None:
        a, b, c = (
            set(pd.util.hash_pandas_object(frame.drop(columns=target), index=False))
            for frame in (train, val, test)
        )
        if a & b or a & c or b & c:
            raise OverlapLeakage("identical predictor rows span partitions")
    if group_col is not None:
        a, b, c = (set(frame[group_col]) for frame in (train, val, test))
        if a & b or a & c or b & c:
            raise OverlapLeakage("group IDs span partitions")

    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / STATE_FILE
    run = _workflow(state_dir)
    previous = json.loads(path.read_text()) if path.exists() else {}
    receipt = state_dir / RECEIPT
    used = previous.get("test_touches", 0) or int(receipt.exists())
    state = {
        "test_fingerprint": _fingerprint(test),
        "train_fingerprint": _fingerprint(train),
        "val_fingerprint": _fingerprint(val),
        "target": target, "time_col": time_col, "group_col": group_col,
        "n_train": len(train), "n_val": len(val),
        "n_test": int(len(test)),
        "test_touches": used,
        "duplicates_dropped": int(dropped),
        "split": kind,
        "created": date.today().isoformat(),
    }
    if used and state["test_fingerprint"] != previous.get("test_fingerprint"):
        raise TestSetAlreadyUsed("a consumed holdout cannot be replaced in this study")
    if run and run["step"] != 6:
        keys = set(state) - {"created", "test_touches"}
        if any(state[k] != previous.get(k) for k in keys):
            raise TestSetTampered("split changed outside step 6, revisit preparation")
    if not used and (not run or run["step"] == 6):
        _save(path, state)
    if run:
        if not _testing(run) or used:
            return train, val, None
        _check_frozen(run, state_dir)
    return train, val, test


class TestSetAlreadyUsed(LeakageError):
    """final_test() was called more than once without a recorded override."""


class TestSetTampered(LeakageError):
    """The frame handed to final_test() is not the one frozen at split time."""


_NEGATED = re.compile(r"\b(?:not|pending|awaiting|todo)\b", re.I)


def _override_allows(pipeline_md: Path, what: str) -> bool:
    if not pipeline_md.is_file():
        return False
    line = re.compile(r"^.*\boverrid(?:e|den)\b.*\b" + re.escape(what) + r"\b.*$", re.I | re.M)
    return any(not _NEGATED.search(m.group(0)) for m in line.finditer(pipeline_md.read_text()))


def final_test(
    predict_fn,
    test: pd.DataFrame,
    *,
    target: str,
    metric_fn,
    state_dir: str | Path = "ml_pipeline",
    pipeline_md: str | Path = "ml_pipeline/PIPELINE.md",
) -> float:
    """Step 14: score ``predict_fn`` on the frozen test set, once, and log the number.

    A second call needs an ``- Override: final test - ...`` line in PIPELINE.md, which the skill
    only writes after the user agreed a new test strategy.
    """
    state_path = Path(state_dir) / STATE_FILE
    pipeline_md = Path(pipeline_md)
    if not state_path.is_file():
        raise LeakageError("no frozen test set: call guard.split() at step 6 first")
    state = json.loads(state_path.read_text())
    if _fingerprint(test) != state["test_fingerprint"]:
        raise TestSetTampered("this is not the test set frozen at step 6")
    run = _workflow(state_path.parent)
    name = getattr(metric_fn, "__name__", "metric")
    if run:
        _check_frozen(run, state_path.parent)
        if state["test_fingerprint"] != run["frozen"]["holdout"] or run["frozen"]["metric"] != name:
            raise LeakageError("the holdout or metric differs from the frozen selection")
    if state.get("target", target) != target:
        raise TestSetTampered("the target changed")
    receipt = state_path.parent / RECEIPT
    override = not run and state["test_touches"] >= 1 and _override_allows(pipeline_md, "final test")
    if (state["test_touches"] >= 1 or receipt.exists()) and not override:
        raise TestSetAlreadyUsed(
            "the test set has already been evaluated once; agree a new test strategy with the user "
            "and record `- Override: final test - ...` in PIPELINE.md before evaluating again"
        )

    # Atomically consume the attempt BEFORE calling any user code. A crash or
    # concurrent scorer must never grant another look at the holdout.
    if not override:
        try:
            with receipt.open("x") as f:
                json.dump({"test_fingerprint": state["test_fingerprint"]}, f)
        except FileExistsError as exc:
            raise TestSetAlreadyUsed("holdout already reserved") from exc
    state["test_touches"] += 1
    _save(state_path, state)
    features = test.drop(columns=[target])
    score = float(metric_fn(test[target].to_numpy(), np.asarray(predict_fn(features))))
    if not math.isfinite(score):
        raise LeakageError("non-finite final score, attempt consumed")
    _save(receipt, {"test_fingerprint": state["test_fingerprint"], "metric": name, "score": score})
    line = f"- Step 14 final test: {name}={score:.4f} (touch {state['test_touches']}, {date.today().isoformat()})\n"
    pipeline_md.parent.mkdir(parents=True, exist_ok=True)
    existing = pipeline_md.read_text().rstrip("\n") + "\n" if pipeline_md.is_file() else ""
    pipeline_md.write_text(existing + line)
    return score


# ------------------------------------------------------------------ profile (step 1)
PROFILE_FILE = "data_profile.json"
SMALL_DATA_ROWS = 5000
IMBALANCE_MINORITY = 0.10
HIGH_CARD_LEVELS = 50
LEAK_CORR = 0.95
LEAK_PURITY = 0.98
LEAK_RANK = 0.999
LEAK_MIN_ROWS = 5  # with fewer rows outside the largest class, chance alone can look like a leak
SAMPLE_ROWS = 200_000
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
# "id" glued to one of these names an entity: custid, EMPID, tripid. Glued to anything else it is a word: nsaid, madrid.
_ENTITY = (
    r"(?:u|g|p|uu|gu|user|person|cust|customer|client|patient|pat|pt|subj|subject|emp|employee|staff|acct|account|member|student|"
    r"device|session|site|order|product|prod|item|transaction|trans|txn|household|hh|store|shop|record|row|passenger|visit|"
    r"admission|hadm|stay|sub|station|unit|business|building|room|flight|route|node|host|job|task|batch|branch|agent|worker|"
    r"encounter|claim|policy|case|ticket|invoice|booking|trip|ride|driver|vehicle|machine|sensor|asset|org|company|dept|team|"
    r"group|family|school|hospital|provider|doctor|physician|merchant|vendor|supplier|seller|buyer|listing|property|movie|song|"
    r"track|post|tweet|video|game|match|player|loan|app|lead|campaign|doc|document|file|image|img|sample|specimen|study|trial|"
    r"participant|respondent|donor|animal|cell|gene|protein|compound|event|message|msg|location|loc|region)")
_ENTITY_ID = re.compile(_ENTITY + "ids?")
_ENTITY_WORD = re.compile(_ENTITY)
# Numbers issued to one person, account or object: medical record, social security, phone, vehicle and so on.
_ISSUED = {"uuid", "guid", "ssn", "mrn", "msisdn", "imei", "iban", "npi", "vin", "barcode"}
_KEY_WORDS = {"id", "ids", "key", "identifier", "serial"} | _ISSUED
_NUMBER_WORDS = {"number", "no", "nr", "num"}
_NUMBERED = {"account", "invoice", "order", "ticket", "record", "phone", "reference", "ref", "case", "card",
             "policy", "customer", "patient", "student", "employee", "serial", "row", "passenger", "member", "client"}
_COUNTERS = {"order", "row", "passenger", "ticket"}  # often a position or a count: a customer's third order
_MUSIC = {"song", "track"}  # the key a song is written in
_LEAK_PART = re.compile(r"outcome|result|label|target", re.I)
_LEAK_WORD = re.compile(r"after|final\w*|actual\w*")
MIN_ID_DENSITY = 0.5  # a 60% training sample of 1..n still covers 0.6 of its range


def _words(name) -> list[str]:
    """Lower-case words of a column name: customer_id, customerID and CustomerId all end in 'id', PAID does not."""
    return [w.lower() for w in _WORD.findall(str(name))]


def id_name(name) -> bool:
    """The name says this column identifies an entity."""
    before, word = ["", "", *_words(name)][-2:]
    if word == "key":
        return before not in _MUSIC and bool(_ENTITY_WORD.fullmatch(before))
    if word in _NUMBER_WORDS:
        return before in _NUMBERED - _COUNTERS
    return word == "id" or word in _ISSUED or bool(_ENTITY_ID.fullmatch(word))


def _key_name(name) -> bool:
    before, word = ["", "", *_words(name)][-2:]
    return id_name(name) or word in _KEY_WORDS or word in _NUMBER_WORDS and before in _NUMBERED


def _leak_name(name) -> bool:
    return bool(str(name).lower().endswith("_y") or _LEAK_PART.search(str(name)) or any(map(_LEAK_WORD.fullmatch, _words(name))))


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else round(x, 4)


def _integer_like(values: pd.Series) -> bool:
    values = values.dropna()
    if not len(values):
        return False
    if pd.api.types.is_integer_dtype(values):
        return True
    if pd.api.types.is_float_dtype(values):
        return bool(np.all(np.mod(values.to_numpy(dtype=float), 1) == 0))
    return False


def _dense(values: pd.Series) -> bool:
    """Distinct integers that fill most of their range, like a row counter. Incomes and populations do not."""
    values = values.dropna()
    span = float(values.max()) - float(values.min()) + 1
    return values.nunique() / span >= MIN_ID_DENSITY


def _column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if holds_dates(series):
        return "datetime"
    n = len(series)
    unique_frac = series.nunique(dropna=True) / n if n else 0.0
    if pd.api.types.is_numeric_dtype(series):
        # Uniqueness alone also describes real measurements, so ask for a second sign of an identifier.
        unique = unique_frac > 0.95 and _integer_like(series)
        return "id" if unique and (_key_name(series.name) or _dense(series)) else "numeric"
    lengths = series.dropna().astype(str).str.len()
    if len(lengths) and lengths.median() > 30:
        return "text"  # free text is almost always unique, so check length before uniqueness
    if unique_frac > 0.95:
        return "id"
    return "categorical"


def _column_stats(full: pd.Series, sample: pd.Series, kind: str) -> dict:
    n = len(full)
    n_unique = int(full.nunique(dropna=True))
    info = {"kind": kind, "missing_frac": round(float(full.isna().mean()), 4),
            "n_unique": n_unique, "unique_frac": round(n_unique / n, 4) if n else 0.0}
    values = sample.dropna()
    if not len(values):
        return info
    if kind == "numeric":
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        outliers = ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).mean() if iqr > 0 else 0.0
        info.update(min=_num(values.min()), median=_num(values.median()), max=_num(values.max()),
                    skew=_num(values.skew()) if len(values) > 2 else 0.0, outlier_frac=round(float(outliers), 4))
    elif kind in ("categorical", "bool"):
        top = values.astype(str).value_counts(normalize=True).head(5)
        info.update(n_levels=int(values.nunique()), top={k: round(float(v), 4) for k, v in top.items()})
    elif kind == "datetime":
        values = to_dates(values)
        info.update(start=str(values.min())[:10], end=str(values.max())[:10])
    elif kind == "text":
        info.update(median_length=int(values.astype(str).str.len().median()))
    return info


def _target_info(y: pd.Series) -> dict:
    values = y.dropna()
    n_unique = int(values.nunique())
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and n_unique > 20:
        return {"name": y.name, "task": "regression", "n_classes": None, "class_balance": None, "minority_frac": None}
    balance = values.astype(str).value_counts(normalize=True)
    return {"name": y.name, "task": "binary" if n_unique == 2 else "multiclass", "n_classes": n_unique,
            "class_balance": {k: round(float(v), 4) for k, v in balance.items()},
            "minority_frac": round(float(balance.min()), 4)}


def _gives_away(purity: float, y: pd.Series) -> bool:
    """One column nearly settles the class. With 1% positives every column is 99% pure, so it must also halve the errors."""
    rest = len(y) - int(y.value_counts().max())
    return purity > LEAK_PURITY and rest >= LEAK_MIN_ROWS and (1 - purity) * len(y) <= 0.5 * rest


def _level_purity(x: pd.Series, y: pd.Series) -> float:
    """Share of rows whose class is the most common one among the OTHER rows of their level, so a rare level proves nothing."""
    table = pd.crosstab(x.astype(str), y.astype(str)).to_numpy()
    if table.shape[1] < 2:
        return 0.0
    ranked = np.sort(table, axis=1)
    rival = np.where(table == ranked[:, [-1]], ranked[:, [-2]], ranked[:, [-1]])
    right = np.where(table - 1 > rival, table, 0)
    alone = table.sum(axis=1) == 1
    right[alone] = table[alone] * (np.arange(table.shape[1]) == table.sum(axis=0).argmax())
    return float(right.sum() / table.sum())


def _band_purity(x: pd.Series, y: pd.Series) -> float:
    """Share of neighbours along x that have the same class. Near 1 when each class fills its own bands of x."""
    mixed = np.random.default_rng(0).permutation(len(x))  # equal cells must not keep the order of the file
    order = mixed[np.argsort(x.fillna(-np.inf).to_numpy(dtype=float)[mixed], kind="stable")]
    labels = pd.factorize(y)[0][order]
    return float((labels[1:] == labels[:-1]).mean())


def _cut_purity(x: pd.Series, positive: np.ndarray) -> float:
    """The same for the best single cut-off. Missing cells count as the lowest value, since a blank can tell too."""
    order = np.argsort(x.fillna(-np.inf).to_numpy(dtype=float), kind="stable")
    x, hits = x.fillna(-np.inf).to_numpy(dtype=float)[order], np.cumsum(positive[order])
    ends = np.flatnonzero(x[1:] > x[:-1])
    if not len(ends):
        return 0.0
    n, left = len(x), ends + 1
    right = (left - hits[ends]) + (hits[-1] - hits[ends])  # negatives below the cut, positives above it
    return float(max(right.max(), n - right.min()) / n)


def _leakage_suspects(df: pd.DataFrame, target: str, time_col, kinds: dict, task: str) -> list[dict]:
    df = df[df[target].notna()]
    y = df[target]
    clock = to_dates(df[time_col]) if time_col in df and holds_dates(df[time_col]) else None
    # Codes for three or more text classes have no order, so a correlation with them means nothing.
    ordered = task == "binary" or pd.api.types.is_numeric_dtype(y)
    y_num = pd.Series(pd.factorize(y)[0], index=y.index).astype(float) if task == "binary" or not ordered else y.astype(float)
    suspects = []
    for col, kind in kinds.items():
        if col == target:
            continue
        if kind == "numeric":
            x = finite_numbers(df[col])
            if x.nunique(dropna=False) > 1 and x.notna().sum() > 2 and y_num.std() > 0:
                varies = ordered and x.std() > 0
                corr = abs(np.corrcoef(x.fillna(x.median()), y_num)[0, 1]) if varies else 0.0
                if corr > LEAK_CORR:
                    suspects.append({"column": col, "reason": f"|corr| with target = {corr:.2f}"})
                elif task == "regression":
                    known = x.notna()
                    order = abs(np.corrcoef(x[known].rank(), y_num[known].rank())[0, 1]) if varies else 0.0
                    if order > LEAK_RANK:
                        suspects.append({"column": col, "reason": f"sorts the rows like the target, rank correlation {order:.3f}"})
                else:
                    purity = _level_purity(x, y) if x.nunique() <= STRATIFY_MAX_CLASSES else _band_purity(x, y)
                    if task == "binary":
                        purity = max(purity, _cut_purity(x, y_num.to_numpy() == 1))
                    if _gives_away(purity, y):
                        suspects.append({"column": col, "reason": f"alone predicts the target in {purity:.1%} of rows"})
        elif kind in ("categorical", "bool") and task != "regression" and df[col].nunique() <= HIGH_CARD_LEVELS:
            # A reason filled in only for customers who left tells by being filled in, however many reasons there are.
            cells = df[col].astype(str)
            purity = max(_level_purity(cells, y), _level_purity(cells == cells.mode()[0], y))
            if _gives_away(purity, y):
                suspects.append({"column": col, "reason": f"predicts target with {purity:.0%} purity"})
        elif kind == "datetime" and clock is not None and col != time_col:
            later = float((to_dates(df[col]) > clock).mean())
            if later > 0.5:
                suspects.append({"column": col, "reason": f"datetime later than {time_col} in {later:.0%} of rows"})
        if _leak_name(col):
            suspects.append({"column": col, "reason": "name suggests post-outcome information"})
    return suspects


def _entity_candidates(df: pd.DataFrame, kinds: dict) -> list[str]:
    out = []
    for col, kind in kinds.items():
        if kind == "datetime":
            continue
        if id_name(col):
            out.append(col)
    return out


def profile(
    df: pd.DataFrame,
    *,
    target: str,
    time_col: str | None = None,
    group_col: str | None = None,
    state_dir: str | Path = "ml_pipeline",
) -> dict:
    """Step 1: describe the data and write ml_pipeline/data_profile.json.

    Everything later in the pipeline — figures, the model playbook, the hook's red flags — reads
    this file instead of re-deriving facts from the data.
    """
    if target not in df.columns:
        raise KeyError(f"target column {target!r} not in frame")
    n = len(df)
    sampled = n > SAMPLE_ROWS
    sample = df.sample(SAMPLE_ROWS, random_state=0) if sampled else df
    kinds = {col: _column_kind(df[col]) for col in df.columns}
    target_info = _target_info(df[target])
    columns = {str(col): _column_stats(df[col], sample[col], kinds[col]) for col in df.columns}
    high_card = [str(c) for c, k in kinds.items() if k == "categorical" and columns[str(c)].get("n_levels", 0) > HIGH_CARD_LEVELS]
    datetime_cols = [str(c) for c, k in kinds.items() if k == "datetime"]
    minority = target_info["minority_frac"]
    result = {
        "schema_version": "1",
        "created": date.today().isoformat(),
        "shape": {"n_rows": int(n), "n_cols": int(df.shape[1]),
                  "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
                  "sampled": bool(sampled), "sample_rows": SAMPLE_ROWS if sampled else None},
        "target": target_info,
        "columns": columns,
        "duplicates": {"exact_row_frac": round(float(df.duplicated().mean()), 4) if n else 0.0},
        # A column that is either "yes" or blank says two things, so blank counts here.
        "constant_columns": [str(c) for c in df.columns if df[c].nunique(dropna=False) <= 1],
        "high_cardinality_categoricals": high_card,
        "datetime_columns": datetime_cols,
        "time_col": time_col,
        "group_col": group_col,
        "entity_candidates": [str(c) for c in _entity_candidates(df, kinds)],
        "leakage_suspects": _leakage_suspects(sample, target, time_col, kinds, target_info["task"]),
        "traits": {
            "n_rows": int(n), "n_features": int(df.shape[1] - 1), "task": target_info["task"],
            "minority_frac": minority,
            "has_datetime": any(not is_birth_date(c) for c in datetime_cols) or time_col is not None,
            "has_groups": group_col is not None,
            "small_data": n < SMALL_DATA_ROWS,
            "imbalanced": target_info["task"] != "regression" and (minority if minority is not None else 1.0) < IMBALANCE_MINORITY,
            "high_card_categoricals": high_card,
        },
    }
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / PROFILE_FILE).write_text(json.dumps(result, indent=2, default=str))
    return result


# ------------------------------------------------------------------ figures (steps 1-2 and any step)
FIGURES_DIR = "figures"


def _plt():
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for figures: pip install matplotlib") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _ledger(pipeline_md: Path, filename: str, explanation: str) -> None:
    line = f"- Figure {filename}: {explanation.strip()}\n"
    pipeline_md.parent.mkdir(parents=True, exist_ok=True)
    existing = pipeline_md.read_text().rstrip("\n") + "\n" if pipeline_md.is_file() else ""
    if line not in existing:
        pipeline_md.write_text(existing + line)


def fig(step: int, name: str, figure, explanation: str, state_dir: str | Path = "ml_pipeline") -> Path:
    """Save a matplotlib figure as ml_pipeline/figures/NN_<slug>.png and record its explanation."""
    if not explanation or not explanation.strip():
        raise ValueError("every figure needs an explanation: what it shows and why it matters")
    plt = _plt()
    figure = getattr(figure, "figure", figure)  # accept an Axes too
    state_dir = Path(state_dir)
    out_dir = state_dir / FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    path = out_dir / f"{int(step):02d}_{slug}.png"
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    _ledger(state_dir / "PIPELINE.md", path.name, explanation)
    return path


def eda_figures(df: pd.DataFrame, *, target: str, time_col: str | None = None,
                state_dir: str | Path = "ml_pipeline") -> list[Path]:
    """The required step 1-2 figures, each with an explanation computed from the data."""
    plt = _plt()
    paths: list[Path] = []
    n = len(df)

    missing = df.isna().mean().sort_values(ascending=False)
    f, ax = plt.subplots(figsize=(8, max(3, 0.25 * len(missing))))
    ax.barh(missing.index.astype(str)[::-1], missing.to_numpy()[::-1])
    ax.set_xlabel("missing fraction")
    ax.set_title("Missing values per column")
    n_missing = int((missing > 0).sum())
    paths.append(fig(1, "missingness", f,
                     f"{n_missing} of {len(missing)} columns have missing values; worst is {missing.index[0]} "
                     f"at {missing.iloc[0]:.1%}." if n_missing else "No column has missing values.", state_dir))

    y = df[target]
    f, ax = plt.subplots(figsize=(6, 4))
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y) and y.nunique() > 20:
        ax.hist(y.dropna(), bins=30)
        ax.set_title(f"Target {target} distribution")
        explanation = (f"{target} ranges {y.min():.3g} to {y.max():.3g} with median {y.median():.3g}; "
                       "a mean-predictor baseline is the number to beat.")
    else:
        balance = y.astype(str).value_counts(normalize=True)
        ax.bar(balance.index, balance.to_numpy())
        ax.set_title(f"Target {target} balance")
        explanation = (f"{target}={balance.index[0]} is {balance.iloc[0]:.1%} of {n:,} rows, so a majority-class "
                       f"dummy scores {balance.iloc[0]:.1%}; the minority share is {balance.min():.1%}.")
    paths.append(fig(2, "target_balance", f, explanation, state_dir))

    numeric = df.select_dtypes("number").drop(columns=[target], errors="ignore").iloc[:, :12]
    if numeric.shape[1]:
        cols = numeric.shape[1]
        rows = int(np.ceil(cols / 4))
        f, axes = plt.subplots(rows, 4, figsize=(12, 2.6 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax, col in zip(axes, numeric.columns):
            ax.hist(numeric[col].dropna(), bins=30)
            ax.set_title(str(col), fontsize=9)
        for ax in axes[cols:]:
            ax.axis("off")
        skewed = [str(c) for c in numeric.columns if abs(float(numeric[c].skew())) > 1]
        paths.append(fig(2, "distributions", f,
                         f"Histograms of {cols} numeric features; {len(skewed)} are strongly skewed "
                         f"({', '.join(skewed[:5]) or 'none'}), which matters for scaling and outliers.", state_dir))

    with_target = df.select_dtypes("number").iloc[:, :30]
    if target in df.columns and target not in with_target.columns:
        with_target = with_target.assign(**{target: pd.factorize(df[target])[0]})
    if with_target.shape[1] >= 2:
        corr = with_target.corr()
        f, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(corr)))
        ax.set_xticklabels([str(c) for c in corr.columns], rotation=90, fontsize=7)
        ax.set_yticks(range(len(corr)))
        ax.set_yticklabels([str(c) for c in corr.columns], fontsize=7)
        f.colorbar(image)
        ax.set_title("Correlations")
        ranked = corr[target].drop(target).abs().sort_values(ascending=False) if target in corr.columns else pd.Series(dtype=float)
        explanation = (f"Strongest correlation with {target}: {ranked.index[0]} ({ranked.iloc[0]:.2f}); anything "
                       "above 0.95 is a leakage suspect." if len(ranked) else "Correlations between numeric features.")
        paths.append(fig(2, "correlations", f, explanation, state_dir))

    datetime_cols = _datetime_columns(df)
    tcol = time_col or (datetime_cols[0] if datetime_cols else None)
    if tcol is not None and holds_dates(df[tcol]):
        when = to_dates(df[tcol])
        counts = when.dt.to_period("M").value_counts().sort_index()
        f, ax = plt.subplots(figsize=(9, 3.5))
        ax.plot([str(p) for p in counts.index], counts.to_numpy())
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        ax.set_title(f"Rows per month over {tcol}")
        paths.append(fig(2, "temporal_coverage", f,
                         f"{tcol} spans {str(when.min())[:10]} to {str(when.max())[:10]} over {len(counts)} months; "
                         "a chronological split must hold out the latest period.", state_dir))
    return paths


def _fold_blocks(train, state, seed, stratify):
    """Return one block number per row. Time block zero is initial history."""
    time_col, group = state["time_col"], state["group_col"]
    n = len(train)
    rng = np.random.default_rng(seed)
    if time_col is not None:
        times = train[time_col]
        if not pd.api.types.is_numeric_dtype(times):
            times = pd.to_datetime(times, utc=True, errors="raise")
        order = np.argsort(times.to_numpy(), kind="stable")
        ordered = times.iloc[order].reset_index(drop=True)
        legal = ordered.ne(ordered.shift(-1)).to_numpy()
        if group is not None:
            ids = train[group].iloc[order].reset_index(drop=True)
            last = pd.Series(np.arange(n)).groupby(ids, observed=True).transform("max")
            legal &= last.cummax().to_numpy() == np.arange(n)
        cuts = np.flatnonzero(legal[:-1]) + 1
        if len(cuts) < 3:
            raise LeakageError("three rolling folds require four independent time blocks")
        blocks = np.empty(n, dtype=int)
        boundaries = []
        for i in range(1, 4):
            choices = cuts[:len(cuts) - (3-i)]
            cut = choices[np.argmin(abs(choices - n*i/4))]
            boundaries.append(cut)
            cuts = cuts[cuts > cut]
        blocks[order] = np.searchsorted(boundaries, np.arange(n), side="right")
        return "rolling", blocks
    if group is not None:
        counts = train[group].value_counts(sort=False)
        weights = np.zeros(3, dtype=int)
        mapping = {}
        for key, count in counts.sort_values(ascending=False, kind="stable").items():
            bucket = int(weights.argmin())
            mapping[key] = bucket
            weights[bucket] += count
        return "group", train[group].map(mapping).to_numpy(dtype=int)
    if stratify:
        labels = train[state["target"]]
        if labels.value_counts().min() < 3:
            raise LeakageError("too few instances per class for three stratified folds")
        blocks = np.empty(n, dtype=int)
        for idx in labels.groupby(labels, observed=True).indices.values():
            blocks[rng.permutation(idx)] = np.arange(len(idx)) % 3
        return "stratified", blocks
    return "random", rng.permutation(n) % 3


def _ordered_hash(frame):
    return hashlib.sha256(_row_hashes(frame).tobytes()).hexdigest()


def selection_plan(train, val, *, numeric_features, stratify=False, seed=42, state_dir="ml_pipeline"):
    """Freeze three training-only folds and pre-model input shift for uncertainty selection."""
    root = Path(state_dir)
    state = json.loads((root / STATE_FILE).read_text())
    run = _workflow(root)
    if state["test_touches"] or (run and run["step"] != 8):
        raise LeakageError("create the selection plan during preprocessing, before fitting")
    if any(_fingerprint(frame) != state[key + "_fingerprint"]
           for key, frame in (("train", train), ("val", val))):
        raise LeakageError("selection requires the frozen training and validation frames")
    forbidden = {state["target"], state["group_col"], state["time_col"]}
    shift = {}
    for col in numeric_features:
        if col in forbidden or col not in train or not pd.api.types.is_numeric_dtype(train[col]):
            raise LeakageError("shift inputs must be eligible numeric predictors")
        a, b = train[col].dropna(), val[col].dropna()
        if len(a) and len(b) and a.std(ddof=0) > 0:
            shift[col] = float(abs(a.mean() - b.mean()) / a.std(ddof=0))
            if not math.isfinite(shift[col]):
                raise LeakageError("non-finite feature shift")
    scheme, blocks = _fold_blocks(train, state, seed, stratify)
    if set(blocks) != set(range(4 if scheme == "rolling" else 3)):
        raise LeakageError("insufficient independent units for three folds")
    plan = dict(scheme=scheme, blocks=blocks.tolist(), train_order=_ordered_hash(train),
                train_fingerprint=state["train_fingerprint"], val_fingerprint=state["val_fingerprint"],
                shift=shift)
    _save(root / "selection.json", plan)
    return plan


def selection_folds(train, *, state_dir="ml_pipeline"):
    """Yield (fit, assessment) training subsets in the order expected by validation.json."""
    root = Path(state_dir)
    plan = json.loads((root / "selection.json").read_text())
    state = json.loads((root / STATE_FILE).read_text())
    if (_ordered_hash(train) != plan["train_order"] or
            _fingerprint(train) != state["train_fingerprint"]):
        raise LeakageError("use the original training frame in its original order")
    blocks = np.asarray(plan["blocks"])
    rolling = plan["scheme"] == "rolling"
    for i in (range(1, 4) if rolling else range(3)):
        fit = train.iloc[blocks < i if rolling else blocks != i]
        check = train.iloc[blocks == i]
        if fit.empty or check.empty:
            raise LeakageError("empty selection fold")
        key = state["group_col"]
        if key is not None and set(fit[key]) & set(check[key]):
            raise LeakageError("group overlap inside selection fold")
        key = state["time_col"]
        if key is not None:
            times = train[key]
            if not pd.api.types.is_numeric_dtype(times):
                times = pd.to_datetime(times, utc=True, errors="raise")
            if times.loc[fit.index].max() >= times.loc[check.index].min():
                raise LeakageError("non-chronological selection fold")
        yield fit.copy(), check.copy()
