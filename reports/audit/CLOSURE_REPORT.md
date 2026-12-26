# Closure report

**1. Status: CLOSED** as an offline research and demonstration system. Closed 26 December 2026.

**2. Dataset coverage.** TLC Yellow Taxi, August 2025 to October 2026 (15 months, 457 days). The grid
has 66 Manhattan zones and 15-minute intervals: 2,895,552 cells. Uber (High Volume, `HV0003`) covers
June to August 2026 and is a separate study. Hourly weather was used in one experiment only.

**3. Models evaluated.** Poisson gradient boosting (scikit-learn), LightGBM, random forest, linear
Poisson regression, and one gradient boosting model per zone.

**4. Final model.** Experiment E17: one scikit-learn `HistGradientBoostingRegressor` with Poisson
loss for all zones, 26 features, trained on every interval from September 2025 to August 2026.

**5. Baseline comparison** on the holdout, MAE in pickups per zone per 15 minutes:

| Method | MAE | Model improves on it by |
|---|---|---|
| **UrbanPulse model** | **3.32** | |
| Zone x time-of-week mean | 4.03 | 17.6% |
| Mean of last 4 weeks | 4.35 | 23.7% |
| Previous 15 minutes | 4.73 | 29.9% |
| Same time last week | 4.98 | 33.3% |
| Same time yesterday | 6.18 | 46.3% |

**6. Evaluation method.** At 10:00 the forecast covers 10:15 to 10:30. All choices were made on five
rolling validation months between December 2025 and August 2026. September and October 2026 were then
scored once. The choice of E17 was committed before scoring (`ec4e3dc`). The result is labelled
`ec4e3dc+dirty` because report files were being edited then; the selected experiment, configuration
and code were already committed.

**7. Final metrics.** MAE 3.32, RMSE 5.52, Poisson deviance 1.30, WAPE 18.4%, bias -0.19, on 386,496
zone-intervals. The 80% intervals covered 80.7%.

**8. Geographic and temporal limits.** Manhattan only, without islands 103-105. Yellow Taxi only. One
year of training data, so yearly patterns are barely tested.

**9. Dashboard.** All five sections were opened in a browser and checked. Each states whether it
shows observations, offline predictions or a simulated forecast. The only server run was local.

**10. Tests.** All 45 pass: data, features and leakage, models, evaluation, experiments, dashboard.

**11. Experiments.** 19 were run.
Accepted: E01 (drop month), E02 (four-week averages), E09 (more training rows), E10 (slower
learning), E16 (E09 and E10 together), E17 (all training rows).
Rejected: E03 relative demand, E04 holiday context, E05 drop-offs, E06 weather, E07 removing
neighbours, E08 LightGBM, E11 recent history only, E12 linear model, E13 random forest, E14 one model
per zone, E15 absolute-error loss, E18 larger trees. E00 is the reference. Adding recent Uber demand
was also tested in the Uber study and rejected.

**12. Remaining limitations.**
- No advantage over repeating the last interval during sudden surges, and only about 40% of a surge
  is anticipated.
- No gain in a few zones with almost no pickups.
- Interval coverage in single zones ranges from 64% to 97%.
- Served trips are not demand, and the setup assumes each pickup is known at once.
- The holdout is now used. Any new model needs later months for a fair test.

**13. Git commit.** The commit that contains this file. Nothing was pushed.

**14. Scientific verdict.** Short-term Yellow Taxi demand in Manhattan can be forecast better than
with any simple rule tested, consistently across days, and with intervals that are reliable on
average. The gain over the strongest simple rule is 18% (95% interval 14% to 21%): useful, not
dramatic. Most of it comes from combining weekly patterns with recent demand and from more training
data, not from a more complex model. Surges remain unsolved with this data.

## Verification

| Check | Result |
|---|---|
| Tests | 45 passed, none skipped |
| Ruff lint and format, mypy | Clean |
| Refit from scratch | Reproduced the stored metrics for the model and every baseline |
| Independent audit (`scripts/audit.py`) | 23 of 23 checks passed |

The audit recounts six random days from the raw files with separate code, recomputes 1,800 feature
values one by one, recomputes MAE and RMSE for the model and five baselines from the saved
predictions, and confirms that no recorded experiment touched the holdout. It was written by the same author as the system, so it is independent
in method, not in authorship.
