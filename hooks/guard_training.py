#!/usr/bin/env python3
"""PreToolUse hook: no model training until the pipeline gates say so.

Claude Code runs this before each matched tool call and pipes the call to stdin as
JSON. Every string in ``tool_input`` is scanned for fitting/training calls, together with
the local scripts a shell command runs. The call is denied unless ``ml_pipeline/PIPELINE.md``
records the gate that unlocks it AND the user approved that gate, as recorded by
``record_approval.py`` in ``ml_pipeline/.approvals.json``:

    no gate approved  ->  nothing is fit; the data is still being understood
    Gate A approved   ->  preprocessing fits (scalers, encoders, imputers) allowed
    Gate B approved   ->  model training allowed
    Gate C approved   ->  evaluating on the test split allowed (once, at step 14)
    always            ->  fitting on the test split is denied

The plugin runs in every project. Where no pipeline exists, only calls that show other signs of
machine learning are denied, and commands that merely read or print text are never scanned.

Managed workflows fail closed and take their gates from workflow.json. Manual sessions report
unexpected hook errors. The user sets ``ML_PIPELINE_ENFORCE=0`` to switch the hook off, or
``ML_PIPELINE_REQUIRE_USER_APPROVAL=0`` to accept gate lines without a recorded approval.
Stdlib only; no subprocesses, no network.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

PIPELINE_REL = Path("ml_pipeline") / "PIPELINE.md"
SEARCH_UP = 4  # look in cwd and this many parent directories
DOC_SUFFIXES = {".md", ".markdown", ".rst", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
# Fitting a map to its bounds or a terminal to its window is not model training.
OTHER_LANGUAGE_SUFFIXES = {
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte", ".html", ".htm", ".css", ".scss", ".java",
    ".kt", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".swift", ".rb", ".php", ".dart", ".lua", ".sql",
}
APPROVALS_FILE = ".approvals.json"
WORKFLOW_FILE = "workflow.json"
SKIP_KEYS = {"old_string", "file_path", "path", "notebook_path", "description", "url", "pattern", "glob", "cwd"}
SNIPPET = 80

# ------------------------------------------------------------------ detection
# `<receiver>.fit(` where receiver is `name` or `Name(...)`; also fit_transform / fit_predict.
FIT_CALL = re.compile(r"(?:\b([A-Za-z_]\w*)\s*(?:\([^()]*\))?)?\.fit(?:_transform|_predict)?\s*\(")
# APIs that only ever train models.
TRAIN_API = re.compile(
    r"\b(?:xgb|xgboost|lgb|lightgbm|catboost)\.(?:train|cv)\s*\(|\btrainer\.train\s*\(|\bTrainer\s*\(|"
    r"\.fit_generator\s*\(|\.fit_one_cycle\s*\(|\bloss\.backward\s*\(|\boptimizer\.step\s*\(|"
    # These fit a model for every fold.
    r"\b(?:cross_val_score|cross_validate|cross_val_predict|learning_curve|validation_curve|"
    r"permutation_test_score)\s*\("
)
# Evaluating a model: predict/score methods and the usual sklearn metric functions.
EVAL_CALL = re.compile(
    r"(?:\.(?:predict|predict_proba|predict_log_proba|decision_function|score|evaluate)|(?<!def )\bfinal_test|"
    r"\b(?:accuracy_score|balanced_accuracy_score|roc_auc_score|average_precision_score|f1_score|"
    r"precision_score|recall_score|log_loss|mean_squared_error|mean_absolute_error|"
    r"root_mean_squared_error|r2_score|classification_report|confusion_matrix|cross_val_score|"
    r"cross_validate|matthews_corrcoef|brier_score_loss|cohen_kappa_score|"
    r"mean_absolute_percentage_error))\s*\("
)
ESTIMATOR = re.compile(
    r"\b\w*(?:Classifier|Regressor|Regression|Ridge|Lasso|ElasticNet|SVC|SVR|NB|KNeighbors|MLP|"
    r"XGB|LGBM|CatBoost|DecisionTree|RandomForest|GradientBoosting|ExtraTrees|AdaBoost|"
    r"Perceptron|SGD|GaussianProcess|Sequential|keras|Booster)\w*\b"
)
TRANSFORMER = re.compile(
    r"\b\w*(?:Scaler|Imputer|Encoder|Vectorizer|PCA|Normalizer|Binarizer|Discretizer|"
    r"Transformer|SelectKBest|TruncatedSVD|PolynomialFeatures)\w*\b"
)
TRANSFORMER_VAR = re.compile(
    r"^(?:scaler|scale|std|mms|imputer|imp|encoder|enc|ohe|ordinal|vectorizer|vec|tfidf|pca|"
    r"svd|preproc|preprocessor|prep|ct|transformer|selector|poly|binner|pipe_prep)\w*$",
    re.I,
)
# test_size=0.2 is a setting, not the test split.
TEST_SPLIT = re.compile(
    r"\b(?:\w+_test|test_(?!(?:size|ratio|frac\w*|split|fold\w*)\s*=)\w+|test|(?:\w*_)?hold_?out\w*|"
    # city_te and te_cols usually mean target encoding, and threshold_outlier is no holdout.
    r"[Xxy]_te|(?:df|data)_te|te_(?:idx|index|df|data|set|x|y)|\w+_tst)\b"
)
# Inside a cross-validation loop these pick the validation rows of a fold.
LOOP = re.compile(r"^([ \t]*)(?:async[ \t]+)?for\b([^:]{1,200}?)\bin\b([^:]{1,300}?):", re.M)
FOLD_LIST = re.compile(r"\bfor\b([^\[\]:]{1,120}?)\bin\b([^\[\]:]{1,200}?\.split\s*\()")
MAX_LOOPS = 200
COMMENT = re.compile(r"#[^\n]*")

# Outside a pipeline project a bare .fit( or .evaluate( proves nothing. Look for a second sign.
ML_LIBRARY = re.compile(
    r"\b(?:sklearn|xgboost|xgb|lightgbm|lgb|catboost|torch|tensorflow|keras|statsmodels|transformers|autogluon|"
    r"flaml|fastai|lightning|prophet|lifelines|sksurv|hdbscan|umap|imblearn|ngboost|tabpfn|pycaret|skorch|jax|flax|optax|"
    r"lightfm|cuml|pmdarima|sktime|gluonts|statsforecast|neuralforecast)\b"
)
ML_RECEIVER = re.compile(
    r"^(?:\w*model|\w*clf|\w*classifier|reg|\w*regressor|\w*estimator|pipe|\w*pipeline|net|learner|"
    r"booster|bst|gbm|rf|lr|svm|knn|automl)(?:_\w+|\d*)$", re.I
)
ML_ARGS = re.compile(
    r"\b(?:X|X_\w+|y_\w+|features\s*,\s*(?:labels|targets?)|\w*train\w*|df_test|test_(?:df|data|dataset|set|ds|loader|x|y|features|labels)|"
    r"(?:\w*_)?hold_?out\w*)\b"
)
XY_ARGS = re.compile(r"\s*x\s*,\s*y\s*(?:,\s*\w+\s*=.*)?", re.S)  # the whole call, not the corner of a rectangle
ML_METHOD = re.compile(r"\.(?:predict_proba|predict_log_proba|decision_function)\s*\(|^\w+\s*\(")

# ------------------------------------------------------------------ gate state
# A ledger line starts the line, or follows the quote in `echo '- Gate A: approved ...' >> PIPELINE.md`.
_LINE = r"(?:^|(?<=['\"]))[ \t]*(?:[-*][ \t]*)?(?:\[[xX]\][ \t]*)?\**"
GATE_LINE = re.compile(_LINE + r"Gate[ \t]+([A-D])\**[ \t]*:\**[ \t]*([^\n]*)", re.I | re.M)
OVERRIDE_LINE = re.compile(
    _LINE + r"Override\**[ \t]*:\**[ \t]*(gate[ \t]+[a-d]|red[ \t]+flag[ \t]+[a-z][a-z-]*[a-z]|final[ \t]+test)\b([^\n]*)",
    re.I | re.M,
)
NEGATED = re.compile(r"\b(?:not|pending|awaiting|waiting|todo|unapproved|blocked|in progress)\b", re.I)
# Releases up to v1.3.0 took any wording and kept no record of the user's reply. A study begun with one keeps its
# gates: a line dated before this day counts as it did then. They are read once, before the first new line.
APPROVALS_SINCE = "2026-12-29"
OLD_GATE = re.compile(r"^(?=.*\bapproved\b).*?\bgate\s*[\[(]?([abcd])\b", re.I)
OLD_OVERRIDE = re.compile(r"\boverrid(?:e|den)\b", re.I)
OLD_TARGETS = (("gate b", re.compile(r"\b(?:gate\s*b|train|training|models?)\b", re.I)),
               ("gate c", re.compile(r"\b(?:gate\s*c|final test|test set)\b", re.I)))
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
REQUIRES = re.compile(r"\b(?:must|needs?|requires?|required|until|unless|once|will|should|to be|after the user)\b", re.I)
NEW_LEDGER_SECONDS = 3600

# ------------------------------------------------------------------ messages
NO_PIPELINE_MSG = (
    "ml-pipeline: model training detected ({0!r}) but there is no ml_pipeline/PIPELINE.md. "
    "Training starts at step 1, not step 10 - run the ml-pipeline skill: inspect the data, do EDA, "
    "define the prediction problem, and get the user's approval at Gate A. "
    "Not an ML project? The user can set ML_PIPELINE_ENFORCE=0."
)
GATE_A_MSG = (
    "ml-pipeline: nothing is fit before Gate A ({0!r}). Finish steps 1-3 (data inspection, EDA, "
    "prediction-problem contract), get the user's explicit approval, and record it in "
    "ml_pipeline/PIPELINE.md as `Gate A: approved YYYY-MM-DD`."
)
GATE_B_MSG = (
    "ml-pipeline: model training is locked until Gate B ({0!r}). Finish steps 4-8 (cleaning, "
    "engineering, split, features, preprocessing), get the user's explicit approval, and record "
    "`Gate B: approved YYYY-MM-DD` in ml_pipeline/PIPELINE.md. If the user wants to skip ahead, explain the "
    "risk and ask `Do you want to override Gate B?`. After a yes, record "
    "`Override: Gate B - user approved training YYYY-MM-DD - reason: ...` instead."
)
GATE_C_MSG = (
    "ml-pipeline: evaluating on the test split is locked until Gate C ({0!r}). The test set is touched "
    "exactly once, at step 14, after the user approves Gate C - tune and select on validation only. "
    "Record `Gate C: approved YYYY-MM-DD` in ml_pipeline/PIPELINE.md first. If the user wants otherwise, ask "
    "`Do you want to override Gate C?`. After a yes, record "
    "`Override: Gate C - user approved evaluating on the test set YYYY-MM-DD - reason: ...`."
)
TEST_MSG = (
    "ml-pipeline: this fits on the test split ({0!r}). The test set is touched exactly once, at "
    "step 14, and is never fit on. Fit on the training split only."
)

NO_PROOF_MSG = (
    "ml-pipeline: the user has not {1} {0} yet. Show them what was done and ask `{2}` in chat. "
    "A yes is recorded automatically, then this works."
)
STATE_MSG = (
    "ml-pipeline: {0} is written by the guard library and by the user's own replies, never by hand. "
    "Ask the user in chat instead."
)

# ------------------------------------------------------------------ gate recording
PROFILE_FILE = "data_profile.json"
FIGURES_DIR = "figures"
MIN_PNG_BYTES = 1024
GATE_REQUIREMENTS = {
    "A": {"profile": True, "figures": {"01": 1, "02": 2}},
    "B": {"figures": {"04": 1}, "rationale": True},
    "C": {"figures": {"12": 1}},
    "D": {"figures": {"13": 1}, "final_test_line": True},
}
RATIONALE_HEAD = re.compile(r"^\s*Model rationale:\s*$", re.I | re.M)
RATIONALE_BULLETS = ("traits", "baseline", "candidates", "ruled out", "metric")
LEDGER = re.compile(r"^\s*-\s*Figure\s+(\S+\.png):\s*\S", re.I | re.M)
FINAL_TEST_LINE = re.compile(r"^\s*-\s*Step 14 final test:", re.I | re.M)
GATE_RECORD_MSG = "ml-pipeline: Gate {0} can't be recorded: {1}."


def gate_status(text: str) -> dict[str, bool]:
    """Whether each gate that ``text`` mentions stands approved. The last line about a gate decides."""
    status = {}
    for match in GATE_LINE.finditer(text):
        status[match.group(1).upper()] = bool(
            re.match(r"(?:approved|overridden)\b", match.group(2), re.I) and not NEGATED.search(match.group(2)))
    return status


def approved_gates_in(text: str) -> list[str]:
    """Gate letters that ``text`` records as approved."""
    return [gate for gate, approved in gate_status(text).items() if approved]


def overrides_in(text: str) -> list[str]:
    """Targets of the override lines in ``text``: 'gate b', 'red flag group-split', 'final test'."""
    return [" ".join(m.group(1).lower().split()) for m in OVERRIDE_LINE.finditer(text)
            if not NEGATED.search(re.split(r"\breason\s*:", m.group(2), flags=re.I)[0])]


# ------------------------------------------------------------------ the user's own approvals
def keep_older_gates(state_dir: Path) -> None:
    """Fix which gates a study brings along from an older release, before anything can edit its ledger."""
    ledger, path = state_dir / PIPELINE_REL.name, state_dir / APPROVALS_FILE
    if path.exists() or not ledger.is_file():
        return
    stat = ledger.stat()
    age = time.time() - min(stat.st_mtime, getattr(stat, "st_birthtime", stat.st_mtime))
    # A ledger written moments ago was not brought along from anywhere, whatever dates it holds.
    found = from_older_release(ledger.read_text(encoding="utf-8", errors="replace")) if age > NEW_LEDGER_SECONDS else (set(), set())
    gates, overrides = found
    note = {"said": "recorded before approvals were kept"}
    data = {"version": 1, "gates": {g: note for g in sorted(gates)}, "overrides": {o: note for o in sorted(overrides)},
            "older": {"gates": sorted(gates), "overrides": sorted(overrides)}}
    try:
        with path.open("x", encoding="utf-8") as out:
            out.write(json.dumps(data, indent=2) + "\n")
    except OSError:
        pass  # another call wrote it, or the folder is read-only and the ledger is read again next time


def write_approvals(path: Path, data: dict) -> None:
    """Replace the file in one step, through a new file that no planted link can redirect."""
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name)
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        out.write(json.dumps(data, indent=2) + "\n")
    os.replace(temp, path)


def withdraw(state_dir: Path, gates: set[str]) -> None:
    """A reopened gate covers work the user has not seen, so the old yes no longer counts."""
    path = state_dir / APPROVALS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["gates"] = {g: entry for g, entry in data["gates"].items() if g not in gates}
        if data.get("older"):
            data["older"]["gates"] = [g for g in data["older"].get("gates", ()) if g not in gates]
        write_approvals(path, data)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass


def load_approvals(state_dir: Path) -> dict | None:
    """What the user approved. None means recorded approvals are not required."""
    if os.environ.get("ML_PIPELINE_REQUIRE_USER_APPROVAL", "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    keep_older_gates(state_dir)
    try:
        data = json.loads((state_dir / APPROVALS_FILE).read_text(encoding="utf-8"))
        older = data.get("older") or {}
        return {"gates": set(data["gates"]), "overrides": set(data["overrides"]),
                "older": (set(older.get("gates", ())), set(older.get("overrides", ())))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"gates": set(), "overrides": set(), "older": (set(), set())}


def from_older_release(markdown: str) -> tuple[set[str], set[str]]:
    """(gates, overrides) that a ledger recorded before approvals were kept, in whatever wording it used."""
    gates: set[str] = set()
    overrides: set[str] = set()
    for line in markdown.splitlines():
        dates = DATE.findall(line)
        if not dates or max(dates) >= APPROVALS_SINCE:
            continue
        exact = overrides_in(line)
        if exact:
            overrides.update(exact)
        elif NEGATED.search(line) or REQUIRES.search(line):
            continue
        elif OLD_OVERRIDE.search(line):
            overrides.update(what for what, pattern in OLD_TARGETS if pattern.search(line))
        elif OLD_GATE.search(line):
            gates.add(OLD_GATE.search(line).group(1).upper())
    return gates, overrides


def unproven(gates: list[str], overrides: list[str], approvals: dict | None) -> str | None:
    """Why these ledger lines do not count yet, or None when the user stands behind all of them."""
    if approvals is None:
        return None
    for gate in gates:
        if gate not in approvals["gates"]:
            return NO_PROOF_MSG.format(f"Gate {gate}", "approved", f"Do you approve Gate {gate}?")
    for what in overrides:
        if what not in approvals["overrides"]:
            name = "Gate " + what[-1].upper() if what.startswith("gate") else what
            return NO_PROOF_MSG.format(name, "agreed to override", f"Do you want to override {name}?")
    return None


def rationale_missing(text: str) -> list[str]:
    """Bullets absent from the Model rationale block; all five when the block itself is absent."""
    head = RATIONALE_HEAD.search(text)
    if not head:
        return list(RATIONALE_BULLETS)
    window = "\n".join(text[head.end():].splitlines()[:12])
    return [b for b in RATIONALE_BULLETS if not re.search(
        r"^[ \t]*-[ \t]*" + re.escape(b) + r"[ \t]*:[ \t]*\S", window, re.I | re.M)]


def gate_problems(gate: str, state_dir: Path, ledger_text: str) -> list[str]:
    """Everything still missing before ``gate`` may be recorded, in the words the agent will read."""
    required = GATE_REQUIREMENTS.get(gate, {})
    problems: list[str] = []
    if required.get("profile") and not (state_dir / PROFILE_FILE).is_file():
        problems.append(f"{PROFILE_FILE} missing")
    figures_dir = state_dir / FIGURES_DIR
    figures = sorted(figures_dir.glob("*.png")) if figures_dir.is_dir() else []
    for prefix, need in required.get("figures", {}).items():
        have = [p for p in figures if p.name.startswith(prefix + "_")]
        if len(have) < need:
            problems.append(f"{FIGURES_DIR}/{prefix}_*.png {len(have)} found (need {need})")
    ledgered = {m.group(1) for m in LEDGER.finditer(ledger_text)}
    for png in figures:
        size = png.stat().st_size
        if size < MIN_PNG_BYTES:
            problems.append(f"{FIGURES_DIR}/{png.name} is {size} bytes (empty?)")
        if png.name not in ledgered:
            problems.append(f"{png.name} has no '- Figure {png.name}:' line")
    if required.get("rationale"):
        missing = rationale_missing(ledger_text)
        if missing:
            problems.append("Model rationale block missing lines: " + ", ".join(missing))
    if required.get("final_test_line") and not FINAL_TEST_LINE.search(ledger_text):
        problems.append("no '- Step 14 final test:' line")
    return problems


def _state_dir_for(tool_input: dict, cwd: str) -> Path:
    """The ml_pipeline/ directory this call concerns: next to the edited PIPELINE.md, else found from cwd."""
    target = str(tool_input.get("file_path") or "")
    if target.endswith("PIPELINE.md"):
        return Path(target).resolve().parent
    found = pipeline_for(tool_input, cwd)
    return found.parent if found else Path(cwd or ".").resolve() / "ml_pipeline"


# ------------------------------------------------------------------ red flags (need a profile)
RED_FLAGS = [
    ("neural-net-small-data", lambda t: bool(t.get("small_data")),
     re.compile(r"\b(?:MLPClassifier|MLPRegressor|Sequential|keras|torch\.nn|nn\.Module|tensorflow|tf\.keras)\b"),
     "a neural net on {n_rows:,} rows overfits and hides it - start with a regularized linear model or gradient boosting"),
    ("random-split-temporal", lambda t: bool(t.get("has_datetime")),
     re.compile(r"\b(?:train_test_split|KFold|StratifiedKFold|ShuffleSplit|RepeatedKFold)\s*\("),
     "the data has a datetime column, so a random split leaks the future into training - use guard.split(time_col=...) or TimeSeriesSplit"),
    ("group-split", lambda t: bool(t.get("has_groups")),
     re.compile(r"\b(?:train_test_split|KFold|StratifiedKFold|ShuffleSplit|RepeatedKFold|TimeSeriesSplit)\s*\("),
     "rows share an entity, so any split that is not group-aware leaks - use guard.split(group_col=...) or GroupKFold"),
    ("accuracy-imbalanced", lambda t: bool(t.get("imbalanced")),
     re.compile(r"scoring\s*=\s*[\"']accuracy[\"']"),
     "the minority class is {minority_pct} of rows, so accuracy rewards ignoring it - select on average_precision, f1, or balanced_accuracy"),
]
RESAMPLE = re.compile(r"fit_resample\s*\(([^)]*)\)")
RED_FLAG_MSG = ("ml-pipeline: red flag {0}: {1}. If the user prefers it anyway, ask `Do you want to override red flag {0}?`. "
                "After a yes, record '- Override: red flag {0} - ...' in ml_pipeline/PIPELINE.md.")


def _load_profile(state_dir: Path) -> dict | None:
    path = state_dir / PROFILE_FILE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        return None


def overridden_flags(markdown: str, approvals: dict | None = None) -> set[str]:
    """Red flags the ledger overrides, limited to those the user agreed to when ``approvals`` is given."""
    agreed = {what for what in overrides_in(markdown) if not unproven([], [what], approvals)}
    older = from_older_release(markdown)[1] if approvals is None else approvals["older"][1]
    return {what[len("red flag "):] for what in agreed | older if what.startswith("red flag ")}


def red_flag(code: str, traits: dict, overrides: set[str]) -> str | None:
    """The first red flag the code trips given the profile's traits, or None."""
    values = {"n_rows": int(traits.get("n_rows") or 0),
              "minority_pct": f"{float(traits.get('minority_frac') or 0):.1%}"}
    trains = ".fit" in code or bool(TRAIN_API.search(code))
    for name, applies, pattern, why in RED_FLAGS:
        if name in overrides or not applies(traits) or not pattern.search(code):
            continue
        if name == "neural-net-small-data" and not trains:
            continue
        return RED_FLAG_MSG.format(name, why.format(**values))
    if "resample-before-split" not in overrides:
        for match in RESAMPLE.finditer(code):
            if "train" not in match.group(1).lower():
                return RED_FLAG_MSG.format("resample-before-split",
                                           f"resampling must fit on the training split only ({match.group(0)[:60]}) - split first, then fit_resample(X_train, y_train)")
    return None


def _strings(obj, out: list[str] | None = None) -> list[str]:
    """Every string value in a tool_input tree, minus keys that describe rather than contain code."""
    out = [] if out is None else out
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key not in SKIP_KEYS:
                _strings(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _strings(value, out)
    elif isinstance(obj, str):
        out.append(obj)
    return out


def _args(text: str, start: int, limit: int = 400) -> str:
    """The argument list starting just after an opening paren, up to its matching close."""
    depth, i = 1, start
    while i < len(text) and i - start < limit:
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    return text[start:i]


def _classify(receiver: str, before: str, args: str) -> str:
    """'transformer' for preprocessing fits, 'model' for anything that looks like training.

    Unknown receivers (``model.fit``, ``clf.fit``) count as models: the conservative
    reading is the one that keeps the test set honest.
    """
    if TRANSFORMER_VAR.match(receiver) or TRANSFORMER.search(receiver):
        return "transformer"
    if ESTIMATOR.search(receiver):
        return "model"
    context = before + args
    if TRANSFORMER.search(context) and not ESTIMATOR.search(context):
        return "transformer"
    return "model"


def _looks_like_ml(receiver: str, call: str, args: str, library: bool) -> bool:
    return bool(library or ML_RECEIVER.match(receiver) or ESTIMATOR.search(receiver) or TRANSFORMER.search(receiver)
                or ML_ARGS.search(args) or XY_ARGS.fullmatch(args) or ML_METHOD.search(call))


def _fold_names(targets: str) -> list[str]:
    """Loop variables that hold the assessment rows of a fold: test, test_idx, test_index."""
    return [name for name in re.findall(r"[A-Za-z_]\w*", targets) if TEST_SPLIT.fullmatch(name)]


def _rename(code: str, names: list[str]) -> str:
    return re.sub(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b", "fold_rows", code) if names else code


def _assigned(name: str, before: str) -> str:
    """The right-hand side last assigned to ``name``, up to the end of its statement."""
    last = None
    for last in re.finditer(rf"^[ \t]*{re.escape(name)}\s*=(?!=)", before, re.M):
        pass
    if last is None:
        return ""
    depth, start = 0, last.end()
    for i in range(start, min(len(before), start + 600)):
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(before[i], 0)
        if before[i] == "\n" and depth <= 0:
            return before[start: i]
    return before[start: start + 600]


def _yields_folds(rows: str, before: str) -> bool:
    """The loop runs over a splitter's folds. A shuffled split made once is a holdout, however it is written."""
    saved = re.search(r"\b([A-Za-z_]\w*)\s*\)?\s*$", rows)
    if ".split(" not in rows and saved:
        rows = _assigned(saved.group(1), before)
    if ".split(" not in rows:
        return False
    made = [rows] + [_assigned(name, before) for name in re.findall(r"\b([A-Za-z_]\w*)\s*\.split\s*\(", rows)]
    for text in made:
        for call in re.finditer(r"ShuffleSplit\s*\(", text):
            if re.search(r"\bn_splits\s*=\s*1\b|^\s*1\s*(?:,|$)", _args(text, call.end())):
                return False
    return True


def _without_fold_rows(code: str) -> str:
    """The code with the assessment rows of each cross-validation loop renamed, inside that loop only."""
    for loop in reversed(list(LOOP.finditer(code))[:MAX_LOOPS]):
        rows, names = loop.group(3), _fold_names(loop.group(2))
        if not names or not _yields_folds(rows, code[: loop.start()]):
            continue
        end = code.find("\n", loop.end())
        end = len(code) if end < 0 else end
        while end < len(code):  # the body is every following line indented deeper than the loop
            stop = code.find("\n", end + 1)
            stop = len(code) if stop < 0 else stop
            line = code[end + 1: stop]
            if line.strip() and len(line) - len(line.lstrip()) <= len(loop.group(1)):
                break
            end = stop
        if re.search(r"^\s*break\b", code[loop.end(): end], re.M):
            continue
        body = _rename(code[loop.end(): end], names)
        # X_test = X[test_index] gives the same rows another name for the rest of the body.
        copies = [n for line in re.findall(r"^\s*([\w \t,]+?)\s*=(?!=).*\bfold_rows\b", body, re.M) for n in _fold_names(line)]
        code = code[: loop.end()] + _rename(body, copies) + code[end:]
    for loop in reversed(list(FOLD_LIST.finditer(code))[:MAX_LOOPS]):
        names, start, depth = _fold_names(loop.group(1)), loop.start(), 0
        if not _yields_folds(loop.group(2), code[: loop.start()]):
            continue
        while start > 0 and names:  # back to the bracket that opens the comprehension
            start -= 1
            depth += {")": 1, "]": 1, "}": 1, "(": -1, "[": -1, "{": -1}.get(code[start], 0)
            if depth < 0:
                code = code[:start] + _rename(code[start: loop.start()], names) + code[loop.start():]
                break
    return code


def analyse(text: str, strict: bool = True) -> dict[str, str | None]:
    """First matching snippet for each kind of finding, or None.

    ``strict`` counts every unknown receiver as a model. Without it a call needs a second sign of
    machine learning: a library, an estimator, a model-like name or X/y/train arguments.
    """
    code = COMMENT.sub("", text)
    library = strict or bool(ML_LIBRARY.search(code) or ESTIMATOR.search(code))
    found: dict[str, str | None] = {"model": None, "transformer": None, "fit_on_test": None, "eval_on_test": None}
    api = TRAIN_API.search(code)
    if api:
        found["model"] = api.group(0)
    for match in FIT_CALL.finditer(code):
        args = _args(code, match.end())
        if not _looks_like_ml(match.group(1) or "", "", args, library):
            continue
        snippet = code[match.start(): match.end() + len(args) + 1][:SNIPPET]
        if TEST_SPLIT.search(args) and found["fit_on_test"] is None:
            found["fit_on_test"] = snippet
        kind = _classify(match.group(1) or "", code[max(0, match.start() - 200): match.start()], args)
        if found[kind] is None:
            found[kind] = snippet
    code = _without_fold_rows(code)
    for match in EVAL_CALL.finditer(code):
        args = _args(code, match.end())
        receiver = re.search(r"\w*$", code[max(0, match.start() - 80): match.start()]).group(0)
        if not _looks_like_ml(receiver, match.group(0), args, library):
            continue
        if (TEST_SPLIT.search(args) or match.group(0).startswith("final_test")) and found["eval_on_test"] is None:
            found["eval_on_test"] = code[match.start(): match.end() + len(args) + 1][:SNIPPET]
    return found


def gate_state(markdown: str, approvals: dict | None = None) -> dict:
    """Which gates count: recorded in PIPELINE.md and, when ``approvals`` is given, approved by the user."""
    gates, overrides = approved_gates_in(markdown), overrides_in(markdown)
    old_gates, old_overrides = from_older_release(markdown) if approvals is None else map(set, approvals["older"])
    # The strict lines have the last word, so "Gate B: pending" reopens a gate whatever its age.
    old_gates -= {m.group(1).upper() for m in GATE_LINE.finditer(markdown)} - set(gates)
    state = {gate: gate in old_gates or gate in gates and not unproven([gate], [], approvals) for gate in "ABCD"}
    for key, what in (("override", "gate b"), ("override_c", "gate c")):
        state[key] = what in old_overrides or what in overrides and not unproven([], [what], approvals)
    # Explains a locked gate that the ledger already claims.
    state["unproven"] = unproven([g for g in gates if not state[g]], [
        what for key, what in (("override", "gate b"), ("override_c", "gate c")) if what in overrides and not state[key]], approvals)
    return state


def find_pipeline(cwd: str) -> Path | None:
    override = os.environ.get("ML_PIPELINE_FILE")
    if override:
        path = Path(override)
        return path if path.is_file() else None
    here = Path(cwd or ".").resolve()
    for _ in range(SEARCH_UP + 1):
        candidate = here / PIPELINE_REL
        if candidate.is_file():
            return candidate
        if here.parent == here:
            break
        here = here.parent
    return None


def working_dir(tool_input: dict, cwd: str) -> str:
    """Where this call works: beside the file it writes, or the folder a command first changes into."""
    target = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
    if target:
        folder = (Path(cwd) / target).parent
        return str(folder) if folder.is_dir() else cwd
    moved = re.match(r"\s*cd\s+(\"[^\"]+\"|'[^']+'|[^\s;&|]+)\s*(?:&&|;|\n)", str(tool_input.get("command") or ""))
    folder = Path(cwd) / os.path.expanduser(moved.group(1).strip("\"'")) if moved else Path(cwd)
    return str(folder) if folder.is_dir() else cwd


SEARCH_SECONDS, SEARCH_FOLDERS = 0.5, 3000
CLOUD_ONLY = 0x40000000  # macOS SF_DATALESS: looking inside would download the folder
NOT_PROJECTS = re.compile(r"^\.|^(?:node_modules|__pycache__|Library)$|\.(?:app|bundle|framework|photoslibrary|xcodeproj|xcarchive)$")


@lru_cache(maxsize=8)
def studies_below(cwd: str) -> tuple[Path, ...]:
    """Ledgers one or two folders below ``cwd``, within a small time budget: this runs before tool calls."""
    base = Path(cwd or ".").resolve()
    if base == Path.home().resolve() or base.parent == base:
        return ()  # too wide to belong to one study
    found, level, seen, deadline = [], [base], 0, time.monotonic() + SEARCH_SECONDS
    for _ in range(2):
        deeper = []
        for folder in level:
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        seen += 1
                        if seen > SEARCH_FOLDERS or time.monotonic() > deadline:
                            return tuple(found)
                        if (NOT_PROJECTS.search(entry.name) or not entry.is_dir(follow_symlinks=False)
                                or getattr(entry.stat(follow_symlinks=False), "st_flags", 0) & CLOUD_ONLY):
                            continue
                        ledger = Path(entry.path) / PIPELINE_REL
                        if os.access(ledger, os.R_OK):
                            found.append(ledger)
                        deeper.append(entry.path)
            except OSError:
                continue
        level = sorted(deeper)
    return tuple(found)


def _study_at(base: Path, cwd: str, names: list[str] = ()) -> Path | None:
    """The study that covers code in ``base``, or in the folder of the script it runs (the first of ``names``).

    A session opened above its studies is covered by them, by the strictest when there are several. A folder
    beside a study is not covered by it.
    """
    here = Path(cwd or ".")
    script = (base / os.path.expanduser(names[0])).parent if names else base
    for folder in (script, base, here):
        found = find_pipeline(str(folder)) if folder.is_dir() else None
        if found:
            return found
    return _strictest([p.resolve() for p in studies_below(cwd)]) if base.resolve() == here.resolve() else None


def _strictest(studies: list[Path | None]) -> Path | None:
    """The study with the fewest approvals. Code outside every study has none at all."""
    unique = list(dict.fromkeys(studies))
    if not unique or None in unique:
        return None
    return unique[0] if len(unique) == 1 else min(unique, key=_approved)


def _approved(ledger: Path) -> int:
    try:
        gates = _gates(ledger)
    except (OSError, ValueError, KeyError, TypeError):
        return -1  # unreadable, so the strictest of all
    return sum(bool(gates[key]) for key in ("A", "B", "C", "override", "override_c"))


def _gates(ledger: Path) -> dict:
    workflow = ledger.parent / WORKFLOW_FILE
    if workflow.exists():
        return managed_gates(workflow)
    return gate_state(ledger.read_text(encoding="utf-8", errors="replace"), load_approvals(ledger.parent))


def pipeline_for(tool_input: dict, cwd: str) -> Path | None:
    """The study whose gates decide about the text of a call. Scripts it runs are judged one by one in main()."""
    if os.environ.get("ML_PIPELINE_FILE"):
        return find_pipeline(cwd)
    target = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
    if not target:
        programs = [p for p in _programs(str(tool_input.get("command") or ""), cwd) if p[1][0] not in ("source", ".")]
        inline = [(base, []) for base, words, _ in programs if _takes_code(words)]
        # Code in the text of a command belongs to python -c, not to x.py. Without either it is written to a file.
        inline = inline or [(base, names) for base, _, names in programs if names]
        if inline:
            return _strictest([_study_at(base, cwd, names) for base, names in inline])
    return _study_at(Path(working_dir(tool_input, cwd)), cwd)


def _named(words: list[str], base: Path, ending: str = "") -> list[Path]:
    """Existing studies whose ml_pipeline/ path these words spell out, in order."""
    found = []
    for word in words:
        for match in re.finditer(r"ml_pipeline(?![\w-])" + ending, word):
            prefix = re.search(r"[^\s'\"=:;|&()<>]*$", word[max(0, match.start() - 300): match.start()]).group(0)
            ledger = base / os.path.expanduser(prefix) / PIPELINE_REL
            if ledger.is_file():
                found.append(ledger.resolve())
    return found


def studies_touched(command: str, cwd: str) -> set[Path]:
    """Every study a command names or works in, so that its older gates are read before it can edit them."""
    touched = set()
    for base, words in _walk(command, cwd):
        found = find_pipeline(str(base)) if base.is_dir() else None
        touched.update([found] if found else [], _named(words, base))
    return touched


def ledger_for(tool_input: dict, cwd: str) -> Path | None:
    """The PIPELINE.md a command writes to, which can belong to another study than the code it runs."""
    ledger = None
    for base, words in _walk(str(tool_input.get("command") or ""), cwd):
        for path in (base / os.path.expanduser(w) for w in words if Path(w).name == PIPELINE_REL.name):
            ledger = path.resolve() if path.is_file() else ledger
    return ledger or pipeline_for(tool_input, cwd)


# The study itself (state_dir="x/ml_pipeline") or its ledger. A file such as metrics.json is only read from there.
WORKPLACE = r"/?(?:PIPELINE\.md)?(?=$|[\s'\")])"


def study_worked_on(tool_input: dict, cwd: str) -> Path | None:
    """The study a past call did work in, or None when it says nothing about that."""
    if tool_input.get("file_path") or tool_input.get("notebook_path"):
        return find_pipeline(working_dir(tool_input, cwd))
    command, worked = str(tool_input.get("command") or ""), None
    scripts = {tuple(words): names for _, words, names in _programs(command, cwd)}
    for base, words in _walk(command, cwd):
        if Path(words[0]).name in {*READERS, *PAGERS, *RECORDERS} and not any(set(w) <= set("<>&|") and ">" in w for w in words):
            continue  # a look at another study, or a commit of it, does not move the work there
        named = _named(words, base, WORKPLACE)
        names = scripts.get(tuple(words), [])
        if named:
            worked = named[-1]
        elif names and words[0] not in ("source", "."):
            folder = (base / os.path.expanduser(names[0])).parent
            worked = (find_pipeline(str(folder)) if folder.is_dir() else None) or find_pipeline(str(base)) or worked
        elif base.resolve() != Path(cwd or ".").resolve() and base.is_dir():
            worked = find_pipeline(str(base)) or worked
    return worked


def decide(found: dict[str, str | None], gates: dict | None) -> str | None:
    """A denial reason, or None to allow. ``gates`` is None when no PIPELINE.md exists."""
    reason = _locked(found, gates)
    waiting = gates.get("unproven") if gates and reason and not found["fit_on_test"] else None
    return waiting or reason


def _locked(found: dict[str, str | None], gates: dict | None) -> str | None:
    if found["fit_on_test"]:
        return TEST_MSG.format(found["fit_on_test"])
    if found["eval_on_test"] and not (gates and (gates["C"] or gates["override_c"])):
        return GATE_C_MSG.format(found["eval_on_test"])
    if not (found["model"] or found["transformer"]):
        return None
    if gates is None:
        return NO_PIPELINE_MSG.format(found["model"]) if found["model"] else None
    if gates["B"] or gates["override"]:
        return None
    if gates["A"]:
        return GATE_B_MSG.format(found["model"]) if found["model"] else None
    return GATE_A_MSG.format(found["model"] or found["transformer"])


def _emit(reason: str | None) -> int:
    if reason is None:
        print("{}")
    else:
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            },
            "systemMessage": reason,
        }))
    return 0


def managed_gates(path: Path):
    run = json.loads(path.read_text())
    step = run["step"]
    if run["mode"] not in ("autonomous", "supervised"):
        raise ValueError("unknown managed workflow mode")
    if run["status"] != "running":
        # Keep status, review and resume commands available while denying fitting.
        return dict(A=False, B=False, C=False, D=False, override=False, override_c=False)
    gates = {letter: letter in run["gates"] and step > end
             for letter, end in zip("ABCD", (3, 8, 12, 16))}
    gates["B"] &= gates["A"]
    gates["C"] &= gates["B"] and step == 14 and bool(run["frozen"])
    gates.update(override=False, override_c=False)
    return gates


# ------------------------------------------------------------------ shell commands
PAGERS = {"less", "more"}  # with options they can write a log file
READERS = {"cat", "head", "tail", "ls", "grep", "egrep", "fgrep", "rg", "ag", "wc", "jq", "diff", "sort",
           "uniq", "cut", "nl", "file", "stat", "tree", "echo", "printf", "pwd", "cd", "which", "find", "true"}
RECORDERS = {"git": {"add", "commit", "status", "diff", "log", "show", "grep", "blame", "push", "pull", "fetch", "branch",
                     "tag", "rev-parse"},
             "gh": {"pr", "issue", "release", "repo", "search"}}
MESSAGE = re.compile(r"\$\(\s*cat\s*<<-?\s*'(\w+)'\n.*?\n[ \t]*\1[ \t]*\n?\s*\)", re.S)


def _without_comments(command: str) -> str:
    """Drop shell comments first: the apostrophes in two of them would pair up and hide the lines between."""
    kept, quote, i = [], "", 0
    while i < len(command):
        ch = command[i]
        if ch == "\\" and quote != "'":
            kept.append(command[i: i + 2])
            i += 2
            continue
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or command[i - 1] in " \t\n;&|("):
            end = command.find("\n", i)
            i = len(command) if end < 0 else end
            continue
        kept.append(ch)
        i += 1
    return "".join(kept)


def _tokens(command: str) -> list[str]:
    """Words and operators. Raises ValueError when the quoting cannot be read."""
    lexer = shlex.shlex(_without_comments(command), posix=True, punctuation_chars="();<>|&\n")
    lexer.whitespace, lexer.whitespace_split, lexer.commenters = " \t\r", True, ""
    return list(lexer)


def _segments(command: str) -> list[list[str]]:
    """Words of each simple command. Raises ValueError when the quoting cannot be read."""
    segments, words = [], []
    for token in _tokens(command):
        if token and set(token) <= set("();|&\n"):
            segments.append(words)
            words = []
        else:
            words.append(token)
    return [s for s in [*segments, words] if s]


OPERATORS = set("();|&\n")
SHELLS = {"bash", "sh", "zsh", "dash"}
INTERPRETER = re.compile(r"^(?:i?python[\d.]*|bash|sh|zsh|dash)$")


class _Place:
    """The folder a shell is in, with what `cd -` and `popd` return to."""

    def __init__(self, folder: Path, before: Path | None = None, stack: tuple[Path, ...] = ()):
        self.folder, self.before, self.stack = folder, before, stack

    def move(self, words: list[str]) -> _Place:
        """The place after cd, pushd or popd. A move the shell would refuse leaves it where it is."""
        to = next((w for w in words[1:] if w == "-" or not w.startswith("-")), None)
        stack = self.stack
        if words[0] == "popd":
            if not stack:
                return self
            target, stack = stack[0], stack[1:]
        elif words[0] == "pushd" and to is None:
            if not stack:
                return self
            target, stack = stack[0], (self.folder, *stack[1:])
        else:
            target = self.before if to == "-" else self.folder / os.path.expanduser(to or "~")
            if target is None:
                return self
            stack = (self.folder, *stack) if words[0] == "pushd" else stack
        return _Place(target, self.folder, stack)


def _walk(command: str, cwd: str) -> list[tuple[Path, list[str]]]:
    """(folder, words) of each simple command, in the folder the shell would run it in."""
    return _follow(command, _Place(Path(cwd or ".")))


def _follow(command: str, place: _Place, depth: int = 4) -> list[tuple[Path, list[str]]]:
    try:
        tokens = _tokens(command)
    except ValueError:
        return []
    found, outer, words, piped = [], [], [], False
    for token in [*tokens, "\n"]:
        if not token or not set(token) <= OPERATORS:
            words.append(token)
            continue
        forks = piped or bool(re.search(r"(?<![|])[|](?![|])|(?<!&)&(?!&)", token))  # a | b and a & run in a copy of the shell
        if words and words[0] in ("cd", "pushd", "popd"):
            place = place if forks else place.move(words)
        elif words:
            inner = _shell_code(words)
            if inner is not None and depth:
                found += _follow(inner, _Place(place.folder, place.before), depth - 1)
            else:
                found.append((place.folder, words))
        if words or "\n" not in token:
            piped = bool(re.search(r"(?<![|])[|](?![|])", token))
        words = []
        for bracket in token:
            if bracket == "(":
                outer.append((place, piped))
                piped = False
            elif bracket == ")" and outer:
                place = outer.pop()[0]
    return found


def _shell_code(words: list[str]) -> str | None:
    """The command line in bash -c '...'."""
    for i, word in enumerate(words):
        if Path(word).name in SHELLS:
            for option, code in zip(words[i + 1:], words[i + 2:]):
                if re.fullmatch(r"-[a-z]*c", option):
                    return code
                if not option.startswith("-"):
                    return None
    return None


def _takes_code(words: list[str]) -> bool:
    """An interpreter given code directly: python -c, python -, a heredoc or a pipe. Not a script, uv or conda."""
    for i, word in enumerate(words):
        if INTERPRETER.match(Path(word).name):
            for option in words[i + 1:]:
                if option == "-" or option.startswith("<") or re.fullmatch(r"-[a-zA-Z]*c", option):
                    return True
                if option == "-m" or not option.startswith("-"):
                    return False
            return True
    return False


def reads_only(command: str) -> bool:
    """Every program only reads, prints or records text, so a mention of model.fit() runs nothing."""
    command = re.sub(r"\d?>{1,2}\s*/dev/null|\d>&\d", " ", MESSAGE.sub("message", command))
    try:
        segments = _segments(command)
    except ValueError:
        return False
    for words in segments:
        if any("$(" in w or "`" in w or set(w) <= set("();<>|&\n") for w in words):
            return False
        program, rest = words[0], words[1:]
        if program in RECORDERS:
            if program == "git" and rest[:1] == ["-C"]:
                rest = rest[2:]
            if not rest or rest[0] not in RECORDERS[program]:
                return False
            # These options run a program or write a file.
            if any(w.startswith(("-O", "--open-files", "--output", "--ext-diff", "--exec")) for w in rest):
                return False
        elif program in PAGERS and not any(w.startswith(("-", "+")) for w in rest):
            continue
        elif program not in READERS or program == "find" and any(w.startswith(("-exec", "-ok", "-delete", "-fprint", "-fls")) for w in rest):
            return False
        elif program in ("sort", "tree") and any(re.match(r"-[a-zA-Z]*o|--output", w) for w in rest):
            return False
        elif program == "rg" and any(w.startswith("--pre") for w in rest):
            return False
        elif program == "uniq" and len([w for w in rest if w == "-" or not w.startswith("-")]) > 1:
            return False  # the second name is an output file
    return bool(segments)


RUNNERS = re.compile(r"^(?:python[\d.]*|ipython|uv|uvx|poetry|pipenv|conda|marimo|jupyter|papermill|torchrun|accelerate|deepspeed|"
                     r"coverage|kernprof|streamlit|"
                     r"bash|sh|zsh|source|\.|nohup|time|env)$")
# These read a script without running it.
INSPECTORS = {"ruff", "black", "flake8", "mypy", "pylint", "isort", "pyright", "py_compile", "compileall", "pyflakes", "bandit",
              "autopep8", "yapf", "codespell", "tokenize", "ast", "wc", "nbstripout", "jupytext"}
EDITORS = {"vim", "vi", "nvim", "nano", "emacs", "code", "cursor", "open", "subl"}
MAX_SCRIPT_BYTES = 2_000_000


def _only_inspects(words: list[str]) -> bool:
    """The program itself is a linter, formatter or editor. An argument with such a name does not count."""
    words = list(words)
    while words and re.match(r"\w+=", words[0]):
        words.pop(0)  # VAR=value in front of the program
    if words[:1] == ["uvx"]:
        words = words[1:]
    elif words[:1] and words[0] in ("uv", "poetry", "pipenv") and words[1:2] == ["run"]:
        words = words[2:]
    program = Path(words[0]).name if words else ""
    if re.match(r"python[\d.]*$", program) and words[1:2] == ["-m"]:
        program = "".join(words[2:3])
    return program in INSPECTORS | EDITORS


def _programs(command: str, cwd: str) -> list[tuple[Path, list[str], list[str]]]:
    """(folder, words, script names) of each simple command that runs code."""
    found = []
    for base, words in _walk(command, cwd):
        runs = any(RUNNERS.match(Path(w).name) for w in words)
        if _only_inspects(words) or not runs and "/" not in words[0]:
            continue
        # Without an interpreter only the program itself runs: ./go.sh, not the file that /bin/cp copies.
        names = [w for w in (words if runs else words[:1]) if Path(w).suffix.lower() in (".py", ".ipynb", ".sh")]
        if names or runs:
            found.append((base, words, names))
    return found


def source_of(base: Path, words: list[str], names: list[str], depth: int = 2) -> str:
    """Source of the local scripts and notebooks one program runs. The plugin's own files are skipped."""
    plugin, sources = Path(__file__).resolve().parents[1], []
    for name in names + [b.replace(".", "/") + ".py" for a, b in zip(words, words[1:]) if a == "-m"]:
        path = (base / os.path.expanduser(name)).resolve()
        try:
            if (not path.is_file() or path.stat().st_size > MAX_SCRIPT_BYTES or path.is_relative_to(plugin)
                    or path.name == "guard.py" and path.parent.name == "ml_pipeline"):
                continue
            source = path.read_text(encoding="utf-8", errors="replace")
            if path.suffix.lower() == ".ipynb":
                cells = json.loads(source)["cells"]
                source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            sources.append(source)
            if path.suffix.lower() == ".sh" and depth:
                sources += [source_of(*program, depth - 1) for program in _programs(source, str(base))]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return "\n".join(sources)


def _after(tool_input: dict, existing: str, text: str) -> str:
    """PIPELINE.md as it would read after this call."""
    if isinstance(tool_input.get("content"), str):
        return tool_input["content"]
    edits = [tool_input, *(e for e in tool_input.get("edits") or [] if isinstance(e, dict))]
    pairs = [(e.get("old_string"), e.get("new_string")) for e in edits]
    pairs = [(old, new) for old, new in pairs if isinstance(old, str) and isinstance(new, str)]
    for old, new in pairs:
        existing = existing.replace(old, new) if old else existing + "\n" + new
    return existing if pairs else existing + "\n" + text


def recording_problem(tool_input: dict, text: str, cwd: str) -> str | None:
    """Why this call may not add its gate or override lines to PIPELINE.md. Lines already there are not re-checked."""
    target = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
    if target and not target.endswith("PIPELINE.md"):
        return None  # a gate line in another file records nothing
    if not target and "PIPELINE.md" not in json.dumps(tool_input):
        return None
    named = None if target else ledger_for(tool_input, cwd)
    state_dir = named.parent if named else _state_dir_for(tool_input, cwd)
    ledger, approvals = state_dir / "PIPELINE.md", load_approvals(state_dir)
    existing = ledger.read_text(encoding="utf-8", errors="replace") if ledger.is_file() else ""
    after = _after(tool_input, existing, text)
    gates = sorted({*approved_gates_in(after)} - {*approved_gates_in(existing)})
    overrides = sorted({*overrides_in(after)} - {*overrides_in(existing)})
    for gate in gates:
        problems = gate_problems(gate, state_dir, existing + "\n" + after)
        if problems:
            return GATE_RECORD_MSG.format(gate, "; ".join(problems))
    problem = unproven(gates, overrides, approvals)
    reopened = {g for g in approved_gates_in(existing) if gate_status(after).get(g) is False}
    if reopened and approvals and not problem:
        withdraw(state_dir, reopened)
    return problem


def state_violation(tool_input: dict, command: str | None, state_dir: Path) -> str | None:
    """The approvals file is evidence of what the user said, so the agent may read it and never write it."""
    target = Path(str(tool_input.get("file_path") or tool_input.get("path") or "")).name
    if target == APPROVALS_FILE:
        return STATE_MSG.format(APPROVALS_FILE)
    if command and (state_dir.is_dir() and re.search(r"\.approvals\.json|\brecord_approval\b", command)
                    or re.search(r"ml_pipeline/\.approvals\.json", command)):
        return STATE_MSG.format(APPROVALS_FILE)
    return None


def judge(code: str, ledger: Path | None, state_dir: Path, managed: bool) -> str | None:
    """Why this code may not run or be written yet, or None."""
    # Red flags: wrong applications the data profile can prove.
    profile = _load_profile(state_dir)
    if managed and profile is None and (state_dir / PROFILE_FILE).exists():
        return "ml-pipeline: unreadable data profile, repair before continuing"
    if profile is not None:
        path = state_dir / PIPELINE_REL.name
        markdown = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        reason = red_flag(COMMENT.sub("", code), profile.get("traits") or {},
                          set() if managed else overridden_flags(markdown, load_approvals(state_dir)))
        if reason:
            return reason
    if ".fit" not in code and not TRAIN_API.search(code) and not EVAL_CALL.search(code):
        return None
    found = analyse(code, strict=bool(managed or ledger))
    if not any(found.values()):
        return None
    return decide(found, managed_gates(state_dir / WORKFLOW_FILE) if managed else _gates(ledger) if ledger else None)


def main() -> int:
    managed = False
    try:
        if os.environ.get("ML_PIPELINE_ENFORCE", "1").strip().lower() in {"0", "false", "off", "no"}:
            return _emit(None)
        payload = json.load(sys.stdin)
        tool_input = payload.get("tool_input") or {}
        cwd = payload.get("cwd") or os.getcwd()
        state_dir = _state_dir_for(tool_input, cwd)
        managed = (state_dir / WORKFLOW_FILE).exists()
        if managed:
            managed_gates(state_dir / WORKFLOW_FILE)  # an unreadable workflow stops everything
        text = "\n".join(_strings(tool_input))
        command = tool_input.get("command") if isinstance(tool_input.get("command"), str) else None
        # 0. Reading, printing and committing text runs no model.
        if command is not None and reads_only(command):
            return _emit(None)
        reason = state_violation(tool_input, command, state_dir)
        if reason:
            return _emit(reason)
        for ledger in studies_touched(command or "", cwd):
            keep_older_gates(ledger.parent)  # before this command can edit it
        # 1. Recording a gate: its artifacts must exist and the user must have approved it.
        reason = recording_problem(tool_input, text, cwd)
        if reason:
            return _emit(reason)
        # 2. Prose and other languages are not Python.
        target = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        if target and Path(target).suffix.lower() in DOC_SUFFIXES | OTHER_LANGUAGE_SUFFIXES:
            return _emit(None)
        # 3. The call itself, then each script it runs, by the gates of the study that code belongs to.
        pipeline = pipeline_for(tool_input, cwd)
        parts = [(text, pipeline)]
        if command and (managed or pipeline or find_pipeline(cwd) or studies_below(cwd)):
            scripts = [(source_of(base, words, names), _study_at(base, cwd, names)) for base, words, names in _programs(command, cwd)]
            if any(APPROVALS_FILE in source for source, _ in scripts):
                return _emit(STATE_MSG.format(APPROVALS_FILE))
            parts += scripts
        for code, ledger in parts:
            folder = ledger.parent if ledger else state_dir
            is_managed = (folder / WORKFLOW_FILE).exists()
            managed = managed or is_managed
            reason = judge(code, ledger, folder, is_managed)
            if reason:
                return _emit(reason)
        return _emit(None)
    except Exception as exc:
        if managed or (Path.cwd() / "ml_pipeline/workflow.json").exists():
            return _emit(f"ml-pipeline: verifier error, paused: {exc}")
        print(json.dumps({"systemMessage": f"ml-pipeline hook error (call allowed): {exc}"}))
        return 0


if __name__ == "__main__":
    sys.exit(main())
