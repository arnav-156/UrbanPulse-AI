# Research report

## Question

Can Yellow Taxi pickups per Manhattan taxi zone and 15-minute interval be forecast better than with
simple rules, using information that ends 15 minutes before the interval starts? Where does the
forecast help, and where does it not?

**Timing.** At 10:00 the forecast covers 10:15 to 10:30. The newest usable interval is 09:45 to
10:00. The tutorial-style variant that predicts 10:00 to 10:15 is reported as "lead 1".

## Result on the holdout

September and October 2026, scored once with experiment E17 (`reports/evaluation/final_results.json`).
386,496 scored cells over 61 days, mean count 18.0.

| Method | MAE | RMSE | Poisson deviance | WAPE | Bias |
|---|---|---|---|---|---|
| **UrbanPulse model** | **3.32** | **5.52** | **1.30** | **18.4%** | -0.19 |
| Zone x time-of-week mean | 4.03 | 7.20 | 1.85 | 22.3% | -0.82 |
| Mean of last 4 weeks | 4.35 | 7.78 | 2.24 | 24.1% | -1.40 |
| Previous 15 minutes | 4.73 | 7.92 | 2.92 | 26.3% | -0.01 |
| Same time last week | 4.98 | 8.65 | 3.29 | 27.6% | -0.62 |
| Same time yesterday | 6.18 | 11.47 | 5.00 | 34.3% | -0.17 |
| Always zero | 18.03 | 29.26 | 200.4 | 100% | -18.03 |

| Model compared with | MAE change | 95% interval | Days better | Zones better |
|---|---|---|---|---|
| Previous 15 minutes | -29.9% | -30.6 to -29.1 | 61 of 61 | 64 of 66 |
| Zone x time-of-week mean | -17.6% | -21.2 to -14.2 | 61 of 61 | 63 of 66 |

**Verdict.** The model is better than every simple rule tested, by a margin well outside sampling
noise. The fair measure of its value is the 18% gain over the time-of-week mean, not the 30% over the
previous interval: a table of weekly averages already captures much of what is predictable.

| MAE by segment | Model | Previous 15 min | Time-of-week mean |
|---|---|---|---|
| Weekday | 3.26 | 4.69 | 3.93 |
| Weekend | 3.47 | 4.85 | 4.30 |
| Night | 1.80 | 2.87 | 2.09 |
| Morning | 2.99 | 4.40 | 3.43 |
| Afternoon | 3.93 | 5.27 | 4.64 |
| Evening | 4.57 | 6.40 | 5.96 |
| Busy cells (51 pickups or more) | 9.59 | 13.06 | 13.09 |
| Quiet cells (9 pickups or fewer) | 1.34 | 1.90 | 1.38 |

- **Where it helps most:** evenings and busy cells, where the errors matter most.
- **Where it does not help:** quiet cells gain almost nothing over the weekly average. The zones where
  it loses (120, 128, 153, 194 and 202, depending on the baseline) have almost no pickups.
- **Busy cells are under-forecast** by 4.5 pickups on average. Part of this is unavoidable, because
  the group is selected by its high outcome.
- **Intervals:** the 80% intervals covered 80.7% overall, and 84.7%, 79.9% and 81.0% at low, middle
  and high forecasts. Per zone, coverage ran from 64% to 97% (median 81%), so do not read them as a
  guarantee for a given zone.
- **September and October agree:** MAE 3.29 and 3.35.

## Related work

- Rodrigues, Markou and Pereira combine event listings with demand series for New York taxi demand
  and report the largest gains during events ([arXiv 1808.05535](https://arxiv.org/abs/1808.05535)).
  This matters for the surge errors below: the missing signal is not in the TLC data.
- Faghih, Safikhani, Moghimi and Kamga model short-term Uber demand in New York with spatio-temporal
  autoregressions and conclude that spatial terms are needed
  ([arXiv 1712.02001](https://arxiv.org/abs/1712.02001)). Experiment E07 tests that here.
- Chen, Thakuriah and Ampountolas use a convolutional network for New York ride-hailing demand
  ([arXiv 2212.03956](https://arxiv.org/abs/2212.03956)). I tried no neural network. Most of the
  remaining error is count noise (see below), which a different architecture cannot remove.
- Conformal prediction gives intervals with a coverage guarantee when errors are exchangeable. Time
  series break that assumption, so coverage is measured here on later months, never assumed.

I found no published study with the same zones, interval, lead and period, so no external number is a
like-for-like benchmark.

## Design

| Part | Period | Use |
|---|---|---|
| Lag warm-up | August 2025 | History for features only |
| Training | From 1 September 2025 | Everything before each scored month |
| Validation | December 2025; February, April, June, August 2026 | All choices |
| Holdout | September and October 2026 | Scored once, after all choices |

Splits were fixed before the data was inspected. Before the holdout was scored, its raw files were
checked for schema, duplicates and missing days, but not for demand patterns or errors.

**Acceptance rule**, written down before the first run: accept a change if MAE falls by at least
0.5% against its parent, the 95% interval from resampling whole days excludes zero, at least 4 of 5
months improve, and Poisson deviance does not rise. Each experiment changes one thing.

**Leakage control.** `tests/test_features.py` overwrites every input after the last observed interval
with an absurd value and checks that no feature or baseline changes, for three lead times. The same
test runs on the serving code.

**Baselines** see exactly the same information. "Zone x time-of-week mean" averages the training
period. "Mean of last 4 weeks" is its rolling version. I added the latter because it adapts to
seasons.

## Pilot: one month

October 2025, three weeks of training, 30 October as the frozen test day
(`experiments/pilot.json`). MAE in pickups per zone per interval:

| Method | Lead 2, 22-29 Oct | Lead 2, 30 Oct | Lead 1, 30 Oct |
|---|---|---|---|
| Previous interval | 5.01 | 5.48 | 4.79 |
| Zone x time-of-week mean | 3.64 | 4.82 | 4.82 |
| Gradient boosting | **3.48** | **4.24** | **3.94** |

The tutorial figure of about 3.6 is in the same range. It is not comparable in detail, because the
month, cleaning and lead differ. On 22-29 October the model beat the time-of-week mean by only 4%,
while the single test day suggested 12%. One day is not enough to judge a model, hence five
validation months.

## Experiments

Lead 2, five validation months, 950,400 scored cells. Change is relative MAE against the parent.

| ID | Change tested | MAE | Change | 95% interval | Decision |
|---|---|---|---|---|---|
| E00 | Gradient boosting on the required features | 3.444 | | | Reference |
| E01 | Drop the month feature | 3.435 | -0.23% | -0.33 to -0.15 | Accept (simpler) |
| E02 | Add four-week slot averages | 3.384 | -1.51% | -1.72 to -1.30 | **Accept** |
| E03 | Add demand relative to usual level | 3.379 | -0.12% | -0.32 to +0.07 | Reject |
| E04 | Add holiday context | 3.383 | -0.01% | -0.08 to +0.06 | Reject |
| E05 | Add recent drop-offs | 3.381 | -0.09% | -0.15 to -0.02 | Reject (too small) |
| E06 | Add observed weather | 3.410 | +0.79% | +0.58 to +1.02 | Reject |
| E07 | Remove neighbouring zones | 3.401 | +0.51% | +0.42 to +0.61 | Reject removal |
| E08 | LightGBM | 3.382 | -0.06% | -0.21 to +0.10 | Reject |
| E09 | Train on 1 in 5 intervals, not 1 in 11 | 3.343 | -1.21% | -1.37 to -1.05 | **Accept** |
| E10 | Learning rate 0.05 and 500 trees | 3.361 | -0.66% | -0.74 to -0.58 | Accept |
| E11 | Train on the last 90 days only | 3.453 | +2.04% | +1.75 to +2.35 | Reject |
| E12 | Linear Poisson regression | 3.461 | +2.28% | +1.91 to +2.67 | Reject |
| E13 | Random forest | 3.495 | +3.30% | +2.61 to +4.10 | Reject |
| E14 | One model per zone | 3.490 | +3.13% | +2.81 to +3.47 | Reject |
| E15 | Optimise absolute error | 3.388 | +0.14% | -0.17 to +0.48 | Reject |
| E16 | E09 and E10 together | 3.321 | -0.66% | -0.72 to -0.59 | **Accept** |
| E17 | Train on every interval | 3.278 | -1.30% | -1.41 to -1.18 | **Accept, final** |
| E18 | Trees twice as large (127 leaves) | 3.316 | -0.13% | -0.21 to -0.06 | Reject (too small) |

E03 to E15 branch from E02, E16 from E09, and E17 and E18 from E16. Runs up to E16 use a subsample of
intervals to keep the loop short on a laptop. Every run is in `experiments/registry.jsonl`.

**Why I stopped.** New features, other algorithms and larger trees no longer pay. More training data
still does (E09, E17), and all of the available period is now used. Extending the history further
back is the most promising next step and is untested.

## Answers to the research questions

**A. Do neighbouring zones help?** Yes, but only a little. Removing them costs 0.5% (E07), in every
validation month. After removing each zone's weekly pattern, adjacent zones correlate at 0.36 and
zones more than 6 km apart at 0.12. A zone's own recent demand already carries most of that signal.

**B. Is there more than the last two intervals?** Yes. This was the largest feature gain. Four-week
averages of the same slot cut error by 1.5% on top of yesterday and last week (E02). A holiday flag
is in the base set, and further holiday context added nothing (E04). Weather made every month worse
(E06). A likely reason is that temperature stands in for season, and most validation months contain
conditions not yet seen in training. Wet intervals average only 3% below the usual level.

**C. Can it see surges coming?** Mostly not. Define a surge as at least 1.5 times the usual level and
10 pickups above it (2.5% of cells). The model anticipates 40% of the extra demand. Its MAE there is
13.0, against 12.9 for simply repeating the last interval. On slumps it anticipates 76%. Surges
probably need outside information such as events or transit disruption.

**D. Does it generalise across months?** Yes, over the period tested. The model beats the previous
interval by 27-31% and the time-of-week mean by 13-42% in every validation month. The largest gain
is in December, when holidays break the weekly pattern. Older data still helps (E11).

**E. Are uncertainty estimates usable?** Yes, on average. Intervals calibrated only on earlier months
covered 79.7-80.7% of outcomes at the 80% level and 94.7-95.3% at the 95% level. Plain Poisson
intervals covered 77.0%, because real variance exceeds the mean, by a factor of 2.5 at the busiest
forecast level.

## How much error is left to remove?

If every forecast were the exact expected rate and counts were Poisson, MAE would still be about
2.66. The final model is at 3.28 on the same months. Real counts vary more than Poisson, so the true floor is higher and
the gap smaller than it looks.

## Uber as a separate population

From June to August 2026 the High Volume files hold about 5.2-5.6 million Uber pickups a month in
Manhattan. Licence `HV0003` is Uber in the TLC data dictionary. Trained on June and July, scored on
August (`reports/evaluation/hvfhv_study.json`):

| Forecasting Uber demand | MAE |
|---|---|
| Model trained on Uber | **4.57** |
| Model trained on Yellow Taxi | 5.11 |
| Zone x time-of-week mean | 5.39 |
| Previous interval | 6.19 |

- **The method transfers, the fitted model does not.** Uber needs its own model.
- **Pooling is not justified.** Daily rhythms are alike (correlation 0.95), but zone levels differ
  (0.70).
- **Recent Uber demand barely helps Yellow forecasts:** -0.40% (interval -0.65 to -0.18), below the
  0.5% threshold, for an extra 500 MB of source data a month.
- **No double counting found.** Yellow files now include Uber-dispatched trips. In a four-hour window
  on 5 August 2026 these matched the High Volume file within 2 seconds no more often (0.5%) than
  street hails did by chance (0.8%).

This study covers three summer months and one validation month. Treat it as indicative.

## Limitations

- One city, one operator type, 14 months. Every validation month is the first of its kind in the
  data. Only the holdout repeats months seen in training (September and October 2025), so the holdout
  is in that respect the easier test, and learning from yearly patterns is barely tested.
- Counts are served trips, not demand. Unserved passengers are invisible.
- The simulation assumes each pickup is known the moment it happens. Real feeds arrive later.
- The five validation months guided several decisions, so validation scores are slightly optimistic.
- Resampling days treats days as independent. Real day-to-day dependence would widen the intervals.
