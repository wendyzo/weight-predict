"""Statistical weight-trend predictor.

Reads a raw weight log (date, time_of_day, weight_kg, cycle_day, note),
fits a linear trend on a 7-day rolling average, optionally corrects that
trend for menstrual-cycle phase, and writes a 7-day forecast into
output/history.json.

No absolute weight value is ever written to output. Every value that
reaches history.json has already been passed through normalize.normalize().
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from normalize import normalize

ROLLING_WINDOW_DAYS = 7
FORECAST_HORIZON_DAYS = 7
DEFAULT_CYCLE_LENGTH_DAYS = 28
MIN_DAYS_FOR_READY = ROLLING_WINDOW_DAYS

# Standard cycle-phase day ranges (1-indexed, inclusive) for a ~28-day cycle.
CYCLE_PHASES = [
    ("menstrual", 1, 5),
    ("follicular", 6, 13),
    ("ovulation", 14, 16),
    ("luteal", 17, DEFAULT_CYCLE_LENGTH_DAYS),
]


def load_weight_log(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["weight_kg"] = pd.to_numeric(df["weight_kg"], errors="coerce")
    df["cycle_day"] = pd.to_numeric(df["cycle_day"], errors="coerce")
    df = df.dropna(subset=["weight_kg"])
    return df


def compute_daily_average(df: pd.DataFrame) -> pd.Series:
    """Average AM/PM entries into a single value per date."""
    daily = df.groupby("date")["weight_kg"].mean().sort_index()
    return daily


def compute_daily_cycle_day(df: pd.DataFrame) -> pd.Series:
    """One cycle_day per date (first non-null value recorded that day)."""
    cycle = df.dropna(subset=["cycle_day"]).groupby("date")["cycle_day"].first()
    return cycle.sort_index()


def compute_rolling_average(daily: pd.Series, window: int = ROLLING_WINDOW_DAYS) -> pd.Series:
    return daily.rolling(window=window, min_periods=1).mean()


def compute_trend(rolling: pd.Series) -> tuple[float, float]:
    """Linear regression of rolling average against day index.

    Returns (slope, intercept) where slope is the per-day change.
    """
    x = np.arange(len(rolling), dtype=float)
    y = rolling.to_numpy(dtype=float)
    if len(x) < 2:
        return 0.0, float(y[-1]) if len(y) else 0.0
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def infer_cycle_length(cycle_days: pd.Series) -> int:
    if cycle_days.empty:
        return DEFAULT_CYCLE_LENGTH_DAYS
    return max(DEFAULT_CYCLE_LENGTH_DAYS, int(cycle_days.max()))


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
    """Average residual (actual - trend) grouped by cycle phase.

    A positive value means that phase historically runs above the trend
    line (e.g. luteal-phase water retention); a negative value means it
    runs below.
    """
    dates = list(rolling.index)
    residuals_by_phase: dict[str, list[float]] = {}
    for i, date in enumerate(dates):
        if date not in cycle_by_date.index:
            continue
        cycle_day = cycle_by_date.loc[date]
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
    today_phase: str | None,
    future_phases: list[str] | None,
) -> tuple[list[float], bool]:
    """Return (forecast values in kg-equivalent trend units, cycle_adjusted)."""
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


def load_history(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "method": "statistical",
        "status": "collecting",
        "dailyActual": [],
        "predictions": [],
        "last_updated": None,
    }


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


def save_history(path: str, history: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
        f.write("\n")


def run(csv_path: str, history_path: str) -> None:
    df = load_weight_log(csv_path)
    if df.empty:
        raise ValueError(f"No usable rows found in {csv_path}")

    daily = compute_daily_average(df)
    cycle_by_date = compute_daily_cycle_day(df)
    rolling = compute_rolling_average(daily)

    slope, intercept = compute_trend(rolling)

    today_date = rolling.index[-1]
    baseline = float(rolling.iloc[-1])
    today_actual = float(daily.iloc[-1])

    cycle_length = infer_cycle_length(cycle_by_date)
    phase_corrections: dict[str, float] = {}
    today_phase = None
    future_phases = None

    if not cycle_by_date.empty and today_date in cycle_by_date.index:
        phase_corrections = compute_phase_corrections(rolling, cycle_by_date, slope, intercept, cycle_length)
        today_cycle_day = float(cycle_by_date.loc[today_date])
        today_phase = get_cycle_phase(today_cycle_day, cycle_length)
        future_phases = [
            get_cycle_phase(d, cycle_length)
            for d in estimate_future_cycle_days(today_cycle_day, FORECAST_HORIZON_DAYS, cycle_length)
        ]

    forecast_values, cycle_adjusted = build_forecast(
        baseline, slope, FORECAST_HORIZON_DAYS, phase_corrections, today_phase, future_phases
    )

    normalized_today_actual = normalize(today_actual, baseline)
    normalized_forecast = [normalize(v, baseline) for v in forecast_values]

    confidence = compute_confidence_label(len(daily))

    history = load_history(history_path)
    history["method"] = "statistical"

    date_str = today_date.isoformat() if hasattr(today_date, "isoformat") else str(today_date)

    history["dailyActual"] = upsert_by_date(
        history["dailyActual"],
        {"date": date_str, "normalized_value": round(normalized_today_actual, 6)},
    )
    history["predictions"] = upsert_by_date(
        history["predictions"],
        {
            "date": date_str,
            "forecast": [round(v, 6) for v in normalized_forecast],
            "cycle_adjusted": cycle_adjusted,
            "confidence": confidence,
        },
    )
    history["status"] = "ready" if len(history["dailyActual"]) >= MIN_DAYS_FOR_READY else "collecting"
    history["last_updated"] = date_str

    save_history(history_path, history)


def main() -> None:
    csv_path = os.environ.get("WEIGHT_LOG_CSV", "../weight-data/raw/weight_log.csv")
    history_path = os.environ.get("HISTORY_JSON_PATH", "output/history.json")
    run(csv_path, history_path)


if __name__ == "__main__":
    main()
