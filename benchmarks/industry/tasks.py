"""Public research tasks. Download from Rdatasets and pin SHA256 before use."""

from pathlib import Path

import pandas as pd

SOURCES = "AER/CASchools AER/HousePrices ISLR/College ISLR/Hitters carData/Salaries datasets/quakes insuranceData/AutoBi ISLR/Wage Ecdat/Computers ggplot2/txhousing ggplot2/economics datasets/Seatbelts ggplot2movies/movies nycflights13/flights insuranceData/dataCar AER/SwissLabor carData/Cowles carData/TitanicSurvival carData/Wells carData/WVS carData/BEPS carData/Chile MASS/birthwt MASS/biopsy ISLR/Caravan openintro/email MASS/fgl MASS/Pima.tr lme4/sleepstudy ISLR/Smarket".split()
TARGETS = "read price Outstate Salary salary mag LOSS wage price median unemploy DriversKilled rating delayed clm participation volunteer survived switch poverty vote vote low class Purchase spam type type Reaction Direction".split()
TASKS = {s.split("/")[1]: (s, t) for s, t in zip(SOURCES, TARGETS, strict=True)}
EXCLUDE = {
    "CASchools": "district school math",
    "Hitters": "NewLeague",
    "AutoBi": "CASENUM ATTORNEY",
    "quakes": "stations",
    "Wage": "logwage",
    "txhousing": "volume date",
    "dataCar": "numclaims claimcst0 X_OBSTAT_",
    "birthwt": "bwt",
    "Smarket": "Today Year",
    "movies": "title votes r1 r2 r3 r4 r5 r6 r7 r8 r9 r10",
    "Seatbelts": "drivers front rear VanKilled",
}
CLOCK = {
    "flights": "time_hour",
    "email": "time",
    "economics": "date",
    "Smarket": "date",
    "Computers": "date",
    "Seatbelts": "date",
    "txhousing": "date",
}
GROUP = {"biopsy": "ID", "sleepstudy": "Subject"}


def prepare(folder, name):
    source, y = TASKS[name]
    path = Path(folder) / "data" / (name + ".csv")
    x = pd.read_csv(path).drop(columns=["rownames", *EXCLUDE.get(name, "").split()])
    if name == "flights":
        # At departure, among completed flights, predict arrival delay over an hour.
        x = x.dropna(subset=["arr_delay"]).copy()
        x[y] = (x.arr_delay > 60).astype(int)
        x = x["time_hour dep_delay origin carrier distance hour minute month day delayed".split()]
    if name == "Computers":
        x["date"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(x.pop("trend"), unit="D")
    if name == "txhousing":
        x["date"] = pd.to_datetime(dict(year=x.year, month=x.month, day=1))
    if name in ("Seatbelts", "Smarket"):
        # Consecutive time index used only for ordering.
        x["date"] = pd.date_range("1969-01-01", periods=len(x), freq="MS" if name == "Seatbelts" else "D")
    out = Path(folder) / "inputs" / path.name
    out.parent.mkdir(exist_ok=True)
    x.to_csv(out, index=False)
    return out, y, CLOCK.get(name), GROUP.get(name)
