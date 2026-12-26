# Project state

**Phase:** closed. See [reports/audit/CLOSURE_REPORT.md](reports/audit/CLOSURE_REPORT.md).

## Selected model
Experiment E17: one Poisson gradient boosting model for all zones, 26 features, trained on every
interval from September 2025 to August 2026. Holdout MAE 3.32 (September and October 2026).

## Decisions
- At 10:00 the forecast covers 10:15-10:30, so the newest usable interval is 09:45-10:00
  (`lead_steps = 2`). Lead 1 is reported as a sensitivity.
- Splits were fixed before looking at the data: validation 2025-12, 2026-02, 04, 06 and 08 (rolling
  origin); holdout 2026-09 and 2026-10, scored once. `final_eval.py` refuses to score it again.
- A pickup is a distinct (vendor, pickup, dropoff, PU, DO): reversals and double reports would
  otherwise count twice.
- Zero-duration trips are kept: vendor 7 never reports a real drop-off time.
- 66 zones: islands 103-105 have no road access. Hours affected by daylight saving are missing.
- The training stride must be coprime with 672, otherwise some times of the week are skipped.
- Yellow Taxi and Uber stay separate populations.
- Animated trips (PyDeck TripsLayer) were considered and left out. TLC data has zones, not routes, so
  any path would be invented.
- No notebooks: each study is a script with its output committed as JSON.

## Known failures and fixes
- CloudFront reads time out under load: downloads retry and resume from the manifest.
- Multi-threaded training stalls on a busy machine: set `OMP_NUM_THREADS=1`.
- Three dashboard pages crashed on a wrong Altair argument. The app tests caught it once the trained
  model existed; before that they were skipped.
- Streamlit does not reload `src/urbanpulse` on change: restart it after editing the package.

## Next action
None required. Ideas are in [TODO.md](TODO.md).
