# TODO

## Done
- [x] Environment audit, TLC documentation, licence notes
- [x] Download and audit August 2025 to October 2026
- [x] One-month pilot
- [x] Rolling-origin experiments E00-E18
- [x] Prediction intervals with measured coverage
- [x] Uber transfer study, kept separate from Yellow Taxi
- [x] One evaluation on the frozen holdout
- [x] Streamlit dashboard
- [x] Tests, documentation and audit

## Ideas, highest expected value first (none started)
- [ ] Extend training history before August 2025. More data was still helping (E09, E17).
- [ ] Add event and transit-disruption data for surges, where the model has no advantage.
- [ ] Calibrate intervals per zone. Coverage now ranges from 64% to 97%.
- [ ] Score later months as TLC publishes them, without changing the model, to measure drift. A new
      model needs a new holdout: September and October 2026 are used up.
- [ ] Simulate delayed trip reports. The current setup assumes pickups are known at once.
