"""Statistical weight-trend prediction — a pure function library.

This module never runs on its own and never writes anything to disk. It is
meant to be imported by a separate, private repository that owns the raw
weight_log.csv and the resulting history.json — see README.md ("How to use
this library") for the calling convention.

Every value this module returns is a real weight in kilograms (or a kg
delta). Nothing here is normalized; normalize.py is a separate, optional
utility a caller may apply on top of these results if it wants relative
values instead.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

ROLLING_WINDOW_DAYS = 7
FORECAST_HORIZON_DAYS = 7
DEFAULT_CYCLE_LENGTH_DAYS = 28

# Standard cycle-phase day ranges (1-indexed, inclusive) for a ~28-day cycle.
CYCLE_PHASES = [
    ("menstrual", 1, 5),
    ("follicular", 6, 13),
    ("ovulation", 14, 16),
    ("luteal", 17, DEFAULT_CYCLE_LENGTH_DAYS),
]

_TRUE_VALUES = {"true", "1", "yes", "y", "t"}


def _parse_bool_column(series: pd.Series) -> pd.Series:
    """Parse true/false, 1/0, or blank values into booleans (blank -> False)."""

    def parse_one(value):
        if pd.isna(value):
            return False
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in _TRUE_VALUES

    return series.map(parse_one)


def load_weight_log(csv_path: str) -> pd.DataFrame:
    """Read a weight_log.csv (date, time_of_day, weight_kg, is_period, note)."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["weight_kg"] = pd.to_numeric(df["weight_kg"], errors="coerce")
    df["is_period"] = _parse_bool_column(df["is_period"])
    df = df.dropna(subset=["weight_kg"])
    return df


def compute_daily_average(df: pd.DataFrame) -> pd.Series:
    """Average AM/PM entries into a single value per date."""
    daily = df.groupby("date")["weight_kg"].mean().sort_index()
    return daily


def compute_daily_period_flag(df: pd.DataFrame) -> pd.Series:
    """One is_period boolean per date (True if any entry that date is flagged)."""
    return df.groupby("date")["is_period"].any().sort_index()


def compute_rolling_average(daily: pd.Series, window: int = ROLLING_WINDOW_DAYS) -> pd.Series:
    return daily.rolling(window=window, min_periods=1).mean()


def compute_trend(rolling: pd.Series) -> tuple[float, float]:
    """Linear regression of rolling average against day index.

    Returns (slope, intercept) where slope is the per-day change in kg.
    """
    x = np.arange(len(rolling), dtype=float)
    y = rolling.to_numpy(dtype=float)
    if len(x) < 2:
        return 0.0, float(y[-1]) if len(y) else 0.0
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def infer_cycle_day_from_period_flags(period_flags: pd.Series) -> pd.Series:
    """Infer each date's cycle day (1-indexed) from a date-sorted series of
    is_period booleans.

    A period start is any date where is_period is True and the previous
    date's is_period was False (the first date counts as a period start if
    it is already True, since there's no earlier data to say otherwise).
    From a period start, cycle_day counts up (1, 2, 3, ...) every
    subsequent date until the next period start resets it back to 1.

    Dates before the first detected period start have no defined cycle
    day and are returned as NaN — callers must handle missing values
    rather than assuming every date has one.
    """
    period_flags = period_flags.sort_index()
    cycle_days = pd.Series(index=period_flags.index, dtype=float)

    previous_flag = False
    current_cycle_day: Optional[int] = None  # None until the first period start is seen

    for date, is_period in period_flags.items():
        is_period = bool(is_period)
        if is_period and not previous_flag:
            current_cycle_day = 1
        elif current_cycle_day is not None:
            current_cycle_day += 1
        # else: still before the first period start -> stays None -> NaN

        cycle_days.loc[date] = current_cycle_day if current_cycle_day is not None else np.nan
        previous_flag = is_period

    return cycle_days


def infer_cycle_length(period_start_dates: list) -> dict:
    """Estimate cycle length (in days) from consecutive period start dates.

    Needs at least two detected period starts to compute one interval.
    With zero or one detected starts, falls back to
    DEFAULT_CYCLE_LENGTH_DAYS and flags the result as estimated rather
    than actually inferred from data. With three or more starts (two or
    more intervals), returns the average interval length, rounded to the
    nearest day.

    Returns {"cycle_length_days": int, "is_estimated": bool}.
    """
    if len(period_start_dates) < 2:
        return {"cycle_length_days": DEFAULT_CYCLE_LENGTH_DAYS, "is_estimated": True}

    sorted_starts = sorted(period_start_dates)
    intervals = [(sorted_starts[i + 1] - sorted_starts[i]).days for i in range(len(sorted_starts) - 1)]
    average_length = round(sum(intervals) / len(intervals))
    return {"cycle_length_days": average_length, "is_estimated": False}


def get_cycle_phase(cycle_day: float, cycle_length: int = DEFAULT_CYCLE_LENGTH_DAYS) -> str:
    """Map a cycle day to a phase name using standard physiological ranges."""
    day = int(cycle_day)
    day = ((day - 1) % cycle_length) + 1
    for name, start, end in CYCLE_PHASES:
        # Scale the last phase (luteal) to absorb any extra days in longer cycles.
        if name == "luteal":
            end = cycle_length
        if start <= day <= end:
            return name
    return CYCLE_PHASES[-1][0]


def compute_phase_corrections(
    rolling: pd.Series,
    cycle_by_date: pd.Series,
    slope: float,
    intercept: float,
    cycle_length: int,
) -> dict[str, float]:
    """Average residual (actual - trend), in kg, grouped by cycle phase.

    A positive value means that phase historically runs above the trend
    line (e.g. luteal-phase water retention); a negative value means it
    runs below. Dates with no defined cycle day (NaN — before the first
    detected period start) are skipped and don't contribute to any
    phase's average.
    """
    dates = list(rolling.index)
    residuals_by_phase: dict[str, list[float]] = {}
    for i, date in enumerate(dates):
        if date not in cycle_by_date.index:
            continue
        cycle_day = cycle_by_date.loc[date]
        if pd.isna(cycle_day):
            continue
        phase = get_cycle_phase(cycle_day, cycle_length)
        trend_value = slope * i + intercept
        residual = rolling.iloc[i] - trend_value
        residuals_by_phase.setdefault(phase, []).append(residual)

    return {phase: float(np.mean(values)) for phase, values in residuals_by_phase.items()}


def estimate_future_cycle_days(last_cycle_day: float, horizon: int, cycle_length: int) -> list[int]:
    return [int(((last_cycle_day - 1 + offset) % cycle_length) + 1) for offset in range(1, horizon + 1)]


def build_forecast(
    baseline_actual: float,
    slope: float,
    horizon: int,
    phase_corrections: dict[str, float],
    today_phase: Optional[str],
    future_phases: Optional[list[str]],
) -> tuple[list[float], bool]:
    """Return (forecast values in kg, cycle_adjusted)."""
    cycle_adjusted = bool(phase_corrections) and today_phase is not None and future_phases is not None
    today_correction = phase_corrections.get(today_phase, 0.0) if cycle_adjusted else 0.0

    forecast = []
    for offset in range(1, horizon + 1):
        value = baseline_actual + slope * offset
        if cycle_adjusted:
            future_phase = future_phases[offset - 1]
            future_correction = phase_corrections.get(future_phase, 0.0)
            value += future_correction - today_correction
        forecast.append(value)
    return forecast, cycle_adjusted


def compute_confidence_label(num_days: int) -> str:
    weeks = num_days // 7
    if weeks <= 0:
        return f"{num_days} days of data"
    return f"{weeks} weeks of data"


def compute_status(num_days: int) -> str:
    """"collecting" until there's at least one full rolling window of days.

    Below ROLLING_WINDOW_DAYS entries, the rolling average (and therefore
    the trend line) isn't meaningful yet. Callers should use this instead
    of inferring readiness from array length themselves.
    """
    return "ready" if num_days >= ROLLING_WINDOW_DAYS else "collecting"


def upsert_by_date(entries: list[dict], new_entry: dict) -> list[dict]:
    """Replace the entry with the same date, or append if it's a new date.

    Every other date's entry is left untouched.
    """
    date = new_entry["date"]
    for i, entry in enumerate(entries):
        if entry["date"] == date:
            entries[i] = new_entry
            return entries
    entries.append(new_entry)
    entries.sort(key=lambda e: e["date"])
    return entries


def run(csv_path: str, existing_history: Optional[dict] = None) -> dict:
    """Compute today's actual weight and a 7-day forecast, in real kg.

    Args:
        csv_path: path to a weight_log.csv, supplied by the caller. Never
            defaulted or hardcoded here.
        existing_history: an already-loaded history dict to merge the new
            entry into (same date overwritten, other dates untouched), or
            None to start a fresh one. This function never reads or writes
            any file itself — loading and persisting existing_history is
            entirely the caller's responsibility.

    Returns:
        A dict: {"method", "status", "dailyActual", "predictions",
        "last_updated"}. All weight values are real kilograms (or kg
        deltas). Nothing is normalized. Apply normalize.normalize()
        yourself if you want relative values instead. Unlike dailyActual
        /predictions (upserted by date), "status" is recomputed fresh on
        every call from the current dailyActual length — it is not
        merged or preserved from existing_history.
    """
    df = load_weight_log(csv_path)
    if df.empty:
        raise ValueError(f"No usable rows found in {csv_path}")

    daily = compute_daily_average(df)
    period_flags = compute_daily_period_flag(df)
    rolling = compute_rolling_average(daily)

    slope, intercept = compute_trend(rolling)

    today_date = rolling.index[-1]
    baseline = float(rolling.iloc[-1])
    today_actual = float(daily.iloc[-1])

    cycle_by_date = infer_cycle_day_from_period_flags(period_flags)
    period_start_dates = [date for date, cycle_day in cycle_by_date.items() if cycle_day == 1]
    cycle_length = infer_cycle_length(period_start_dates)["cycle_length_days"]

    phase_corrections: dict[str, float] = {}
    today_phase = None
    future_phases = None

    today_cycle_day = cycle_by_date.loc[today_date] if today_date in cycle_by_date.index else float("nan")

    if pd.notna(today_cycle_day):
        phase_corrections = compute_phase_corrections(rolling, cycle_by_date, slope, intercept, cycle_length)
        today_phase = get_cycle_phase(today_cycle_day, cycle_length)
        future_phases = [
            get_cycle_phase(d, cycle_length)
            for d in estimate_future_cycle_days(today_cycle_day, FORECAST_HORIZON_DAYS, cycle_length)
        ]

    forecast_values, cycle_adjusted = build_forecast(
        baseline, slope, FORECAST_HORIZON_DAYS, phase_corrections, today_phase, future_phases
    )

    confidence = compute_confidence_label(len(daily))

    history = existing_history or {
        "method": "statistical",
        "status": "collecting",
        "dailyActual": [],
        "predictions": [],
        "last_updated": None,
    }
    history["method"] = "statistical"

    date_str = today_date.isoformat() if hasattr(today_date, "isoformat") else str(today_date)

    history["dailyActual"] = upsert_by_date(
        history["dailyActual"],
        {"date": date_str, "weight_kg": round(today_actual, 3)},
    )
    history["predictions"] = upsert_by_date(
        history["predictions"],
        {
            "date": date_str,
            "forecast_kg": [round(v, 3) for v in forecast_values],
            "cycle_adjusted": cycle_adjusted,
            "confidence": confidence,
        },
    )
    history["status"] = compute_status(len(history["dailyActual"]))
    history["last_updated"] = date_str

    return history


if __name__ == "__main__":
    # Manual test harness only — never writes a file, never runs in CI.
    # Usage: python predict.py path/to/weight_log.csv [path/to/existing_history.json]
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py <weight_log.csv> [existing_history.json]", file=sys.stderr)
        raise SystemExit(1)

    csv_arg = sys.argv[1]
    existing_arg = None
    if len(sys.argv) > 2:
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            existing_arg = json.load(f)

    print(json.dumps(run(csv_arg, existing_arg), indent=2, ensure_ascii=False))
