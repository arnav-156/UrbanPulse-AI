# Data card

## Sources

| Data | Source | Use |
|---|---|---|
| Yellow Taxi trip records, 2025-08 to 2026-10 (15 files, about 1 GB) | [NYC TLC trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Demand counts |
| Taxi zone lookup and shapefile | Same page | Zone names, geometry, adjacency |
| High Volume FHV records, 2026-06 to 2026-08 | Same page, read remotely | Separate Uber study |
| Hourly weather, Central Park (KNYC) | [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml) | Rejected experiment E06 |
| US federal holidays | Python package `holidays` | Holiday indicator |

`data/raw/manifest.json` records URL, size, SHA-256, `Last-Modified` and retrieval time of every
TLC file. TLC can revise published files, so a later download may differ from these hashes.

## Terms and attribution

TLC publishes the records openly. I found no explicit licence on the download page. The TLC states
that the trip data was collected by technology providers, that it did not create the data, and that
it makes no representations as to their accuracy. The Iowa Environmental Mesonet places its data in
the public domain. Raw files are not redistributed in this repository.

## Unit of observation

One road-accessible Manhattan taxi zone x one 15-minute interval of New York wall-clock time.
457 days x 96 intervals x 66 zones = 2,895,552 cells.

The TLC lookup lists 69 Manhattan zones. Zones 103, 104 and 105 (Governors, Ellis and Liberty
Islands) have no road access and had 2 recorded pickups in October 2025. They are excluded, because
counting them as perfect zero forecasts would flatter every metric.

## Schema

Columns read: `VendorID`, `tpep_pickup_datetime`, `tpep_dropoff_datetime`, `PULocationID`,
`DOLocationID`, `payment_type`; `total_amount` for the audit only. Files have 20 columns until May
2026 and 21 from June 2026, when `request_source` (origin of an app request) was added.
`cbd_congestion_fee` exists throughout, having started in January 2025.

## Cleaning decisions

Monthly counts are in `reports/evaluation/data_quality.json`.

| Finding | Size | Decision |
|---|---|---|
| Reversed charges: the same trip appears twice, once with a negative amount | 13,000-71,000 pairs a month | Count each distinct (vendor, pickup, dropoff, PU, DO) once |
| Since July 2026 (and partly in May) vendor 1 also reports app-requested trips twice, as payment types 0 and 1 | 58,000-130,000 pairs a month from July 2026 | Same rule. Row counting would have inflated demand, most of all in the holdout |
| Near-duplicates that differ by seconds | A few hundred in August 2026 | Left in: negligible, and not provably duplicates |
| Vendor 7 always reports dropoff = pickup | 40,000-67,000 trips a month | Keep. The usual "drop zero durations" filter would delete a whole vendor |
| Dropoff before pickup | 0-3 a month, 1,435 in November 2025 | Drop. 1,431 of the November cases are the hour when clocks went back |
| Trips over 3 hours | 850-2,200 a month | Keep. The pickup is still a pickup |
| Pickups outside the file's month | 7-46 a month | Drop |
| Unknown or out-of-range zone (264, 265) | 5,000-8,500 a month, about 0.2% | Drop. Some may be Manhattan pickups, so counts are slightly low |
| Voided trips (payment type 6) | 0 | Rule exists, never triggered |
| Missing timestamps | 0 | None needed |

**Daylight saving.** Timestamps are naive local time. On 2 November 2025 the 01:00 hour happened
twice, and on 8 March 2026 the 02:00 hour did not exist. These 8 intervals are *missing*, not zero,
and are neither trained on nor scored.

## Zero demand versus missing reports

Absent zone-intervals are set to zero because reporting looks complete: all 457 days are present, no
15-minute interval has zero pickups citywide, and the vendors with material volume (1, 2 and 7)
report every day. Vendor 6 (under 0.3% of trips) has 5 silent days in May 2026.

Six days fall below 60% of their usual level: Thanksgiving, Christmas, 27 December 2025, 25 and 26
January 2026, and 23 February 2026. All vendors report on them, so they are kept as real demand.

## Known biases

- **Pickups are not demand.** Unserved passengers are invisible, so counts understate demand where
  taxis are scarce.
- Yellow Taxi only. In June 2026 Uber alone made about 5.3 million Manhattan pickups, more than
  Yellow. Northern Manhattan is thinly covered by Yellow Taxi.
- About a fifth of Yellow trips in August 2026 were requested through Uber (`HV0003`), so platform
  policy shifts can change these counts.
- Files appear about two months late. Nothing here is real time.
