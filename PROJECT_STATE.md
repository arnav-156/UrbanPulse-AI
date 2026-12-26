# Project state

**Phase:** 2 (data acquisition), with phases 4-6 code written and unit-tested.

## Decisions
- Forecast timing follows the brief's example: at 10:00 predict 10:15-10:30, so the newest usable
  interval is 09:45-10:00 (`lead_steps = 2`). Lead 1 is reported as a sensitivity.
- Splits were fixed before looking at data: validation months 2025-12, 2026-02/04/06/08 (rolling
  origin); final holdout 2026-09 and 2026-10, scored once.
- A pickup is a distinct (vendor, pickup, dropoff, PU, DO): reversal rows would double-count.
- Zero-duration trips are kept: vendor 7 never reports a real drop-off time.
- 66 zones: islands 103-105 have no road access. DST-affected hours are missing, not zero.
- Training subsample stride must be coprime with 672, otherwise times of the week are skipped.

## Known failures and fixes
- CloudFront reads time out under load: downloads retry and resume from the manifest.
- The machine is shared with other jobs: run models with OMP_NUM_THREADS=1 in background.

## Next action
Finish downloads, run `scripts/build_dataset.py`, then `scripts/run_experiments.py`.
