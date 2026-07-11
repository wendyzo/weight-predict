# weight-predict

A pure algorithm library for weight-trend prediction. **This repo never
runs, holds no data, and produces no output of its own.** It has no
`.github/workflows`, no scheduled jobs, no CI, and no committed output
file — the only thing here is importable Python logic.

It's meant to be imported (cloned or installed as a dependency) by a
separate, private repository that owns the actual weight log — e.g. a
`weight-data` repo with its own `raw/weight_log.csv`. That private repo
is the one that executes `predict.py`, and it's the one that ends up
holding real, absolute weight values. This repo (`weight-predict`) is
public and safe to fork precisely because it never touches real data —
it's the math, not the data.

## How to use this library

From your own private data repo, import `predict` (either by installing
this repo as a dependency, adding it as a git submodule, or vendoring
the two files directly — any of those works, since it's just plain
Python with no framework assumptions) and call `run()` with the path to
your own CSV:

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

Your `weight_log.csv` needs these columns: `date, time_of_day,
weight_kg, cycle_day, note`.

`run()` returns a plain dict — **all weight values are real kilograms**,
not normalized:

```jsonc
{
  "method": "statistical",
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

Repeated calls upsert by date: the same date's entry is recomputed and
overwritten, every other date is left untouched — so `dailyActual` and
`predictions` can be accumulated into a running history across many runs
without losing older entries. This library never reads or writes that
history file itself; loading and persisting it is entirely your caller's
responsibility.

If you'd rather store relative/normalized values instead of absolute
kg (e.g. because your own downstream consumer, like a blog, shouldn't
see real numbers), apply `normalize.normalize(value, baseline)` yourself
on top of `run()`'s output — it's not called automatically.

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

## Files

| File | Purpose |
|---|---|
| `predict.py` | Core prediction logic — pure functions, no I/O side effects, no hardcoded paths |
| `normalize.py` | Optional relative-value formula, not called by `predict.py` automatically |
| `requirements.txt` | Python dependencies |
