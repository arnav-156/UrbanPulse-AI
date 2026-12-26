"""Do Uber-dispatched Yellow trips (request_source HV0003) also appear in the HVFHV file?

Matches one weekday morning on pickup zone, drop-off zone and pickup time within 60 s. Street
hails, which cannot be in the HVFHV file, give the chance match rate.
"""

import json

from urbanpulse.config import RAW, REPORTS, load_config
from urbanpulse.preprocessing import connect

START, END = "2026-08-05 08:00", "2026-08-05 12:00"

if __name__ == "__main__":
    url = f"{load_config()['data']['base_url']}/trip-data/fhvhv_tripdata_2026-08.parquet"
    with connect() as con:
        con.execute("INSTALL httpfs; LOAD httpfs; SET http_timeout=120; SET http_retries=8")
        con.execute(
            f"""CREATE TEMP TABLE h AS SELECT pickup_datetime AS p, PULocationID AS pu,
                  DOLocationID AS dz FROM read_parquet('{url}')
                WHERE hvfhs_license_num = 'HV0003'
                  AND pickup_datetime BETWEEN '{START}' AND '{END}'"""
        )
        con.execute(
            f"""CREATE TEMP TABLE y AS SELECT DISTINCT VendorID, tpep_pickup_datetime AS p,
                  tpep_dropoff_datetime AS d, PULocationID AS pu, DOLocationID AS dz,
                  max(request_source) OVER (PARTITION BY VendorID, tpep_pickup_datetime,
                    tpep_dropoff_datetime, PULocationID, DOLocationID) AS src
                FROM read_parquet('{(RAW / "yellow_tripdata_2026-08.parquet").as_posix()}')
                WHERE tpep_pickup_datetime BETWEEN '{START}' AND '{END}'"""
        )
        rows = con.execute(
            """SELECT CASE WHEN src = 'HV0003' THEN 'uber_dispatched_yellow'
                           WHEN src IS NULL THEN 'street_hail_yellow' ELSE 'other_ehail' END AS k,
                 count(*) AS trips,
                 avg((EXISTS (SELECT 1 FROM h WHERE h.pu = y.pu AND h.dz = y.dz
                      AND abs(epoch(h.p) - epoch(y.p)) <= 60))::INT) AS match_60s,
                 avg((EXISTS (SELECT 1 FROM h WHERE h.pu = y.pu AND h.dz = y.dz
                      AND abs(epoch(h.p) - epoch(y.p)) <= 2))::INT) AS match_2s
               FROM y GROUP BY 1 ORDER BY 1"""
        ).fetchall()
        n = con.execute("SELECT count(*) FROM h").fetchone()
    out = {"window": [START, END], "uber_hvfhv_trips": n[0] if n else 0}
    out |= {
        k: {"trips": t, "match_60s": round(a, 4), "match_2s": round(b, 4)} for k, t, a, b in rows
    }
    (REPORTS / "evaluation" / "hvfhv_overlap.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
