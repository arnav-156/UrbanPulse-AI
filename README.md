# UrbanPulse AI

Forecasts how many Yellow Taxi pickups each Manhattan taxi zone will have in a coming 15-minute
interval. At 10:00 it predicts 10:15 to 10:30 for 66 zones, using only what was observed by 10:00.

This is an offline research and demonstration system built on historical public data. It is not a
dispatch, driver-routing or real-time system, and it does not predict individual passengers,
addresses or driver availability.

## Result

On two months the model never saw (September and October 2026, 386,496 zone-intervals), it is off by
**3.32 pickups on average**, where the average count is 18. That is 30% better than repeating the
previous interval and 18% better than the strongest simple rule, on every one of the 61 days.

| Method | MAE | RMSE | Poisson deviance | WAPE | Bias |
|---|---|---|---|---|---|
| **UrbanPulse model** | **3.32** | **5.52** | **1.30** | **18.4%** | -0.19 |
| Zone x time-of-week mean | 4.03 | 7.20 | 1.85 | 22.3% | -0.82 |
| Mean of last 4 weeks | 4.35 | 7.78 | 2.24 | 24.1% | -1.40 |
| Previous 15 minutes | 4.73 | 7.92 | 2.92 | 26.3% | -0.01 |
| Same time last week | 4.98 | 8.65 | 3.29 | 27.6% | -0.62 |
| Same time yesterday | 6.18 | 11.47 | 5.00 | 34.3% | -0.17 |
| Always zero | 18.03 | 29.26 | 200.4 | 100% | -18.03 |

It does not help everywhere. It is no better than repeating the last interval during sudden surges,
and it gains nothing in a few zones with almost no pickups. Its 80% prediction intervals covered 80.7%
of outcomes overall, but between 64% and 97% in single zones.

![Dashboard: predicted pickups per zone as 3D bars over Manhattan, beside the busiest and quietest zones](docs/dashboard.jpg)

*Offline prediction for 15 October 2026, 18:00-18:15, beside what happened. Map: OpenStreetMap
contributors, CARTO.*

## Why 15 minutes

Demand in one zone changes a lot within an hour, and a driver can usually reach a neighbouring zone
in about 15 minutes. A forecast that skips the interval already in progress is therefore the
shortest one that could be acted on. It is also harder than predicting the very next interval,
which is what most tutorials do. Both are reported in [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

## How it works

1. **Data.** 15 months of TLC Yellow Taxi records, August 2025 to October 2026.
   [DATA_CARD.md](DATA_CARD.md) lists sources and every cleaning decision.
2. **Counting.** One pickup per distinct trip. TLC files contain reversed charges and, since July
   2026, app trips reported twice. Counting rows would inflate demand.
3. **Grid.** Zone x 15-minute counts. Quiet intervals are zeros. The hours lost or repeated by
   daylight saving are missing values.
4. **Features.** Zone and location, calendar, recent demand (15 minutes to 2 hours), the same slot
   yesterday, last week and over four weeks, and demand in neighbouring zones and the whole borough.
5. **Model.** One scikit-learn `HistGradientBoostingRegressor` with Poisson loss for all zones.
   [MODEL_CARD.md](MODEL_CARD.md) covers use and failure modes.
6. **Intervals.** 80% prediction intervals calibrated on out-of-sample errors, with measured coverage.

## Install

Python 3.12 or newer. No GPU. About 3 GB of disk and 2 GB of free memory.

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.lock.txt` holds the exact versions behind the reported numbers.

## Run the pipeline

```
python scripts/download_data.py        # about 1 GB; resumes if interrupted
python scripts/build_dataset.py        # audit, demand grid, features
python scripts/run_experiments.py baselines E00 E01 E02 E09 E16 E17
python scripts/final_eval.py --verify  # refit and check the committed holdout metrics
```

The holdout has been scored already, so `final_eval.py` refuses to score it again. `--verify` refits
the model, checks the committed numbers, and writes the model and predictions the dashboard needs.

On a busy machine set `OMP_NUM_THREADS=1`. With many competing processes, multi-threaded training
was far slower here than a single thread.

## Dashboard

```
streamlit run dashboard/app.py
```

Five sections: Overview, Live-style forecast, Historical analysis, Model evaluation and Experiment
comparison. Each page says whether it shows observed data, offline predictions or a simulated
forecast. The background map comes from CARTO and needs internet; the zones and bars do not.

## Tests

```
python -m pytest
ruff check .
mypy
```

Tests that need the trained model are skipped until the pipeline has run.

## Layout

```
configs/      data coverage, splits, experiment definitions and acceptance rule
src/urbanpulse/   ingestion, cleaning, features, models, evaluation, intervals, serving, map
scripts/      pipeline steps and one-off studies
experiments/  registry.jsonl (every run, accepted or not) and baseline scores
docs/         dashboard screenshot
reports/      metrics behind every number in the documents, and the final audit
dashboard/    Streamlit app
tests/        data, feature, leakage, model, experiment and app tests
```

Trip data: NYC Taxi & Limousine Commission. Weather: Iowa Environmental Mesonet.
