# Model card: UrbanPulse demand model

**Status: research and demonstration only. Not for production, dispatch or driver guidance.**

## Summary

| | |
|---|---|
| Model | scikit-learn `HistGradientBoostingRegressor`, Poisson loss, one model for all zones |
| Output | Expected Yellow Taxi pickups per zone in one 15-minute interval, with an 80% interval |
| Area | 66 road-accessible Manhattan taxi zones. Islands 103-105 are not forecast |
| Horizon | At time T the forecast covers T+15 to T+30 minutes |
| Training data | 1 September 2025 to 31 August 2026 ([DATA_CARD.md](DATA_CARD.md)) |
| Inputs | 26 features: zone, calendar, recent demand, same slot in the past, neighbours |
| Hardware | CPU |

## Results on the holdout

September and October 2026, 386,496 zone-intervals. MAE and RMSE are pickups per zone per 15 minutes.

| Method | MAE | RMSE | Poisson deviance | WAPE | Bias |
|---|---|---|---|---|---|
| **UrbanPulse model** | **3.32** | **5.52** | **1.30** | **18.4%** | -0.19 |
| Zone x time-of-week mean | 4.03 | 7.20 | 1.85 | 22.3% | -0.82 |
| Mean of last 4 weeks | 4.35 | 7.78 | 2.24 | 24.1% | -1.40 |
| Previous 15 minutes | 4.73 | 7.92 | 2.92 | 26.3% | -0.01 |
| Same time last week | 4.98 | 8.65 | 3.29 | 27.6% | -0.62 |
| Same time yesterday | 6.18 | 11.47 | 5.00 | 34.3% | -0.17 |
| Always zero | 18.03 | 29.26 | 200.4 | 100% | -18.03 |

## Intended use

- Studying how predictable short-term taxi demand is.
- Teaching time-series evaluation without leakage.
- Exploring recurring hotspots and hypothetical repositioning in recorded data.

## Not intended for

- Sending drivers anywhere, setting prices or allocating service. The model does not know where
  vehicles are, and it would tend to favour areas that are already well served.
- Real-time use. TLC publishes trips about two months late.
- Uber, Lyft or other operators. A model trained on Yellow Taxi was clearly worse on Uber demand than
  one trained on Uber.
- Other cities, other boroughs, or individual passengers.

## Evaluation

All choices were made on five validation months between December 2025 and August 2026, each predicted
by a model trained only on earlier data. September and October 2026 were scored once afterwards.
Details are in [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

## Known failure modes

- **Sudden surges.** When demand jumps to at least 1.5 times its usual level, the model is no better
  than repeating the last interval, and it anticipates only about 40% of the jump.
- **Quiet zones.** Zones with almost no pickups gain nothing. Forecasts near zero are still correct
  on average.
- **Unusual days.** Errors are largest on busy December days and on some winter and June weekends.
- **Drift.** There is no automatic retraining. A change in how vendors report trips, like the one in
  July 2026, could shift counts without warning.
- **Missing history.** The model accepts missing lags, but accuracy with long gaps is untested.

## Uncertainty

Intervals come from past forecast errors grouped by forecast level. Coverage was measured, not
assumed. It holds on average and by forecast level, not for every zone or for surges.

## Fairness and social impact

The target is served trips. Neighbourhoods that taxis avoid look like low demand. Acting on these
forecasts would reinforce that pattern.

## Loading the model

`models/final_model.joblib` is created locally by the pipeline and is not in the repository. joblib
files can run code when loaded, so load only files you created.
