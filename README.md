# weight-predict

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](requirements.txt)
[![No I/O](https://img.shields.io/badge/side--effects-none-brightgreen.svg)](#design-principles)

A pure algorithm library for weight-trend prediction, driven by a 7-day
rolling average, a linear trend, and menstrual-cycle-phase correction.

**This repo never runs, holds no data, and produces no output of its
own.** It has no `.github/workflows`, no scheduled jobs, no CI, and no
committed output file — the only thing here is importable Python logic,
meant to be consumed by a separate, private repository that owns the
actual data.

## Table of contents

- [Design principles](#design-principles)
- [Installation](#installation)
- [Quick start](#quick-start)
- [API reference](#api-reference)
- [Output schema](#output-schema)
- [Branches](#branches)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [License](#license)

## Design principles

| Principle | What it means here |
|---|---|
| **No execution** | No workflow, cron job, or entry point runs this code automatically. It is called, never scheduled. |
| **No data** | No CSV, no history file, no sample data ships in this repo. |
| **No hardcoded paths** | Every function takes its inputs as arguments. Nothing defaults to a file location. |
| **No forced side effects** | `predict.py` never reads or writes a file except the CSV path it's explicitly given. Persisting output is entirely the caller's job. |
| **No forced normalization** | Output is real kilograms. Normalizing is opt-in (see [`normalize.py`](normalize.py)), not automatic. |

The intended split of responsibilities:

```
┌─────────────────────────┐        ┌──────────────────────────────┐
│  weight-predict (this)  │        │  your private data repo       │
│  public, no data         │  import │  e.g. "weight-data"           │
│                          │ ──────▶ │  owns raw/weight_log.csv      │
│  predict.py, normalize.py│         │  calls run(), persists output │
└─────────────────────────┘        └──────────────────────────────┘
```

## Installation

No package is published; consume this repo directly, e.g. as a git
submodule or a vendored copy inside your own private data repo:

```bash
git submodule add https://github.com/<owner>/weight-predict.git vendor/weight-predict
pip install -r vendor/weight-predict/requirements.txt
```

Requirements:

| Package | Version |
|---|---|
| Python | 3.9+ |
| pandas | >=2.0 |
| numpy | >=1.24 |

## Quick start

```python
from predict import run

# csv_path is entirely up to you — nothing in this library assumes a
# location. Point it at your own weight_log.csv.
history = run(csv_path="raw/weight_log.csv")

# On subsequent runs, pass in whatever you loaded from your own
# persisted history so past dates are preserved and only today's
# entry is added/overwritten:
existing = json.load(open("history.json"))
history = run(csv_path="raw/weight_log.csv", existing_history=existing)

json.dump(history, open("history.json", "w"), indent=2)
```

Your `weight_log.csv` needs these columns:

| Column | Type | Notes |
|---|---|---|
| `date` | `YYYY-MM-DD` | One or more rows per date |
| `time_of_day` | string | e.g. `AM` / `PM` — averaged per date |
| `weight_kg` | float | Required |
| `is_period` | bool, optional | true on days of menstruation; enables cycle-length inference and phase correction |
| `note` | string, optional | Not used by the algorithm |

## API reference

The public entry point is `run()`. Everything else in `predict.py` is a
composable pure function you can call independently if you want finer
control (e.g. to inspect the fitted trend or phase corrections directly).

### `run(csv_path, existing_history=None) -> dict`

Computes today's actual weight and a 7-day forecast, in real kg, upserted
into `existing_history` by date.

| Parameter | Type | Description |
|---|---|---|
| `csv_path` | `str` | Path to a `weight_log.csv`. Required — never defaulted. |
| `existing_history` | `dict \| None` | A previously returned history dict to merge into, or `None` to start fresh. |

Returns a `dict` — see [Output schema](#output-schema).

### Supporting functions

| Function | Signature | Purpose |
|---|---|---|
| `load_weight_log` | `(csv_path: str) -> pd.DataFrame` | Parse and clean the raw CSV |
| `compute_daily_average` | `(df: pd.DataFrame) -> pd.Series` | Average AM/PM entries into one value per date |
| `compute_daily_period_flag` | `(df: pd.DataFrame) -> pd.Series` | One `is_period` boolean per date (true if any entry that date is flagged) |
| `compute_rolling_average` | `(daily: pd.Series, window: int = 7) -> pd.Series` | 7-day rolling average |
| `compute_trend` | `(rolling: pd.Series) -> tuple[float, float]` | Linear regression → `(slope, intercept)` in kg/day |
| `infer_cycle_day_from_period_flags` | `(period_flags: pd.Series) -> pd.Series` | Reconstruct each date's cycle day from `is_period` flags (day 1 = a False→True transition, counts up until the next one; `NaN` before the first detected period) |
| `infer_cycle_length` | `(period_start_dates: list) -> dict` | Average interval between detected period starts → `{"cycle_length_days": int, "is_estimated": bool}`. `is_estimated: true` (falls back to `DEFAULT_CYCLE_LENGTH_DAYS` = 28) when fewer than 2 period starts have been detected. |
| `get_cycle_phase` | `(cycle_day: float, cycle_length: int = 28) -> str` | Map a cycle day to `menstrual` / `follicular` / `ovulation` / `luteal` |
| `compute_phase_corrections` | `(rolling, cycle_by_date, slope, intercept, cycle_length) -> dict[str, float]` | Average trend residual per phase, in kg. Skips any date whose cycle day is `NaN`. |
| `estimate_future_cycle_days` | `(last_cycle_day, horizon, cycle_length) -> list[int]` | Project future cycle days |
| `build_forecast` | `(baseline_actual, slope, horizon, phase_corrections, today_phase, future_phases) -> tuple[list[float], bool]` | 7-day forecast in kg, cycle-adjusted if data allows |
| `compute_confidence_label` | `(num_days: int) -> str` | Human-readable data-volume indicator |
| `compute_status` | `(num_days: int) -> str` | `"collecting"` below one rolling window of days, `"ready"` at or above it |
| `upsert_by_date` | `(entries: list[dict], new_entry: dict) -> list[dict]` | Replace same-date entry, append otherwise, leave all others untouched |

### `normalize.normalize(value, baseline) -> float`

Optional. `result = (value - baseline) / baseline`. Not called by
`predict.py` automatically — apply it yourself on top of `run()`'s
output if your downstream consumer should see relative values instead
of absolute kg (e.g. a public-facing blog).

## Output schema

```jsonc
{
  "method": "statistical",
  "status": "ready",              // "collecting" | "ready" — see below
  "dailyActual": [
    { "date": "2026-07-05", "weight_kg": 54.82 }
  ],
  "predictions": [
    {
      "date": "2026-07-05",           // the day the forecast was made ("today")
      "forecast_kg": [54.80, 54.79, 54.78, 54.77, 54.76, 54.75, 54.74],
      // 7 values = predicted weight_kg for date+1 .. date+7
      "cycle_adjusted": true,         // whether menstrual-cycle correction was applied
      "confidence": "8 weeks of data" // human-readable data-volume indicator
    }
  ],
  "last_updated": "2026-07-05"
}
```

All weight values are real kilograms — nothing is normalized. Repeated
calls to `run()` upsert by date: the same date's entry is recomputed and
overwritten, every other date is left untouched, so `dailyActual` and
`predictions` accumulate into a running history across many runs without
losing older entries. `predict.py` never reads or writes this file
itself; loading and persisting it is entirely the caller's
responsibility.

`status` is the one exception to upsert semantics — it's recomputed from
scratch on every call (`"collecting"` below `ROLLING_WINDOW_DAYS`
entries in `dailyActual`, `"ready"` at or above it) and always reflects
current state, not a merged history. **Consumers should branch on
`status`, not on `dailyActual.length` or emptiness** — render a
"collecting data" progress state while `status: "collecting"`, and only
switch to the 7-day forecast chart once `status: "ready"`.

## Branches

- **`main`** — statistical method. Rolling average + linear regression +
  cycle-phase correction (buckets historical days into menstrual /
  follicular / ovulation / luteal phases using standard day ranges, and
  corrects the trend for each phase's average deviation, so cyclical
  water retention isn't mistaken for a real trend). No training, no
  external model — cheap to run and transparent.
- **`ml`** (future) — a learned model (not yet implemented), trained on
  the same `weight_log.csv` shape, expected to expose the same `run()`
  calling convention as `main` so a caller can switch branches without
  changing how it invokes this library.

## Repository layout

| File | Purpose |
|---|---|
| `predict.py` | Core prediction logic — pure functions, no I/O side effects, no hardcoded paths |
| `normalize.py` | Optional relative-value formula, not called by `predict.py` automatically |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT |

## Contributing

By submitting a pull request to this repository, you agree that your
contribution is licensed under the same terms as this repository (MIT),
and may be used, modified, and redistributed — including in commercial
contexts — by the repository owner or anyone else, under those terms.

Issues and pull requests are welcome. Since this repo has no data and no
execution surface, the fastest way to validate a change locally is the
built-in manual test harness:

```bash
python predict.py path/to/weight_log.csv [path/to/existing_history.json]
```

This prints the resulting history dict as JSON to stdout — it never
writes a file and isn't wired into any CI.

## License

[MIT](LICENSE) — permissive: fork, modify, and redistribute freely,
including in closed-source projects, as long as the copyright notice is
kept.
