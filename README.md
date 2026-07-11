# weight-predict

Algorithm for a personal weight-trend prediction project.

**This repo contains no personal data.** It reads a raw weight log from a
separate private repository at workflow run time, computes a trend
forecast, and writes only **normalized, relative** values to
`output/history.json`. No absolute weight (kg) value is ever committed
here — see [Privacy model](#privacy-model) below.

## How it works

1. A private companion repo (`weight-data`, not part of this repo) stores
   `raw/weight_log.csv` with columns: `date, time_of_day, weight_kg,
   cycle_day, note`.
2. `.github/workflows/run-predict.yml` checks that repo out at runtime
   using a read-only, fine-grained PAT (`DATA_REPO_PAT` secret), so the
   raw data never lives in this repo's git history. This workflow only
   *receives* the trigger — `weight-data` is responsible for firing the
   `repository_dispatch` (`data-updated`) event on push, via its own
   workflow and its own PAT with dispatch permission on this repo. That
   workflow and secret live in `weight-data`, not here.
   > **Assumption:** the checkout step targets
   > `${{ github.repository_owner }}/weight-data` — i.e. it assumes the
   > `weight-data` repo has the *same owner* as this repo. If you ever
   > move either repo to a different account/org, update the
   > `repository:` field in `run-predict.yml` accordingly.
3. `predict.py`:
   - averages AM/PM entries into one daily weight, then computes a 7-day
     rolling average
   - fits a linear trend (slope = daily change) on the rolling average
   - if `cycle_day` is present, buckets historical days into menstrual /
     follicular / ovulation / luteal phases (standard day ranges) and
     computes each phase's average deviation from the trend line, to
     avoid mistaking cyclical water retention for a real trend
   - projects the next 7 days using the (phase-corrected) slope
   - converts today's actual value and the 7-day forecast into relative
     changes from today's rolling average via `normalize.py`, and writes
     the result into `output/history.json`
4. The workflow commits the updated `output/history.json` straight to
   `main`. The blog consumes it via jsDelivr, e.g.:
   `https://cdn.jsdelivr.net/gh/<owner>/weight-predict@main/output/history.json`

## Privacy model

- No kg values, raw dates-to-weight mappings, or the source CSV ever
  enter this repo.
- The only values written to `output/history.json` are the output of
  `normalize.normalize(value, baseline) = (value - baseline) / baseline`
  — i.e. a unitless relative change from that day's own rolling-average
  baseline.
- The private `weight-data` repo (and the PAT used to read it) are the
  only place actual weight data exists.

## `output/history.json` schema

The file accumulates one entry per calendar day it has run — **existing
dates are never deleted**, and re-running on the same date overwrites
only that date's entry (recomputed from the latest data), so the blog can
query "what prediction did we make on any past day."

```jsonc
{
  "method": "statistical",       // "statistical" (main) or "ml" (ml branch)
  "status": "ready",             // "collecting" | "ready" — see below
  "dailyActual": [
    { "date": "2026-07-05", "normalized_value": 0.02 }
    // normalized_value = normalize(that day's actual daily average, that day's rolling-average baseline)
  ],
  "predictions": [
    {
      "date": "2026-07-05",              // the day the forecast was made ("today")
      "forecast": [0.01, 0.015, 0.02, 0.018, 0.01, 0.005, 0.0],
      // 7 values = normalized prediction for date+1 .. date+7,
      // each normalize(predicted_value, baseline_on(date))
      "cycle_adjusted": true,            // whether menstrual-cycle correction was applied
      "confidence": "8 weeks of data"    // human-readable data-volume indicator
    }
  ],
  "last_updated": "2026-07-05"
}
```

`status` is `"collecting"` while `dailyActual.length` is below one rolling
window (7 days) — the trend line isn't meaningful yet. It flips to
`"ready"` once there's enough history. **Consumers (e.g. the blog)
should branch on `status`, not on array length or emptiness** — render a
quiet "collecting data" state while `status: "collecting"`, and only
mount the chart once `status: "ready"`. Don't try to render a line chart
against 0-6 data points.

### For forkers

If you fork this repo to track your own data: point `WEIGHT_LOG_CSV` (or
the `weight-data` checkout step) at your own private CSV with the same
five columns, set your own `DATA_REPO_PAT` secret, and the pipeline
produces the same schema above — nothing else needs to change.

## Branches

- **`main`** — statistical method. Rolling average + linear regression +
  cycle-phase correction. No training, no external model. Cheap to run,
  transparent, good baseline.
- **`ml`** (future) — a learned model (not yet implemented) trained on
  the same `weight_log.csv` shape. It will import the same
  `normalize.py` so its `history.json` output uses the *identical*
  normalization scheme as `main`, letting the blog plot both methods'
  predictions on one chart and compare them directly. `ml` is expected to
  write `"method": "ml"` and otherwise follow the exact schema above.

## Files

| File | Purpose |
|---|---|
| `predict.py` | Core prediction logic |
| `normalize.py` | Shared normalization formula, imported by both branches |
| `requirements.txt` | Python dependencies |
| `.github/workflows/run-predict.yml` | Triggers the pipeline on data updates and on a daily schedule |
| `output/history.json` | Accumulated, append-only prediction history (served via jsDelivr) |
