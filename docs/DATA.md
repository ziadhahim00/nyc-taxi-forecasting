# Data reference

## Stages

| Stage | Module | Result |
|---|---|---|
| Ingestion | `ingest.py` | Untouched raw file, SHA-256, size; a changed file is kept beside the old version |
| Schema validation | `schema.py` | Stops if a consumed column is missing or retyped; other columns may change freely |
| Cleaning | `clean.py` | Each row is accepted, or quarantined under its first matching reason |
| Reversal links | `reversals.py` | Suspected reversal records linked one to one to the trip they mirror; none are deleted |
| Hourly aggregation | `aggregate.py` | Every listed zone and every hour of the month |
| Quality checks | `quality.py` | Errors block publication; the previously published version stays in place |
| Storage | `storage.py` | `<layer>/year=YYYY/month=MM/`, swapped in whole; one manifest per month |

Rejection reasons, in order: `missing_timestamp`, `outside_month`, `invalid_zone_id`, `excluded_zone` (264 "Unknown" and
265 "Outside of NYC"), `nonexistent_local_time`. Repeated trips are kept.

## The `zone_hour` table

| Column | Meaning |
|---|---|
| `zone_id`, `pickup_date`, `pickup_hour` | Key. Local New York clock time exactly as recorded |
| `raw_pickup_count` | Every accepted record |
| `suspected_reversal_count` | Records that mirror another trip with a negative fare |
| `adjusted_pickup_count` | Raw minus suspected reversals: **the forecasting target** |
| `hour_status` | `active`; `zero`: other zones have trips this hour; `source_gap`: no trip in the whole city; `nonexistent_local_hour`: skipped by the spring clock change |
| `is_repeated_hour` | The autumn hour that happens twice. The source cannot tell the two apart, so the count covers both |
| `year`, `month` | Partition columns |

The three counts are null, not 0, when unknown.

## Suspected reversals

A record is linked only when its fare and total are negative and another record has the same vendor, pickup time,
drop-off time, pickup zone and distance with the same fare as a positive amount. A negative fare on its own changes
nothing.

## Forecast features

The forecast for day D uses the calendar and counts recorded before 00:00 on D: zone, hour, day of week, weekend, US
federal holiday, month, season, the same hour one day and one week earlier, and the mean of the same hour over the
previous four weeks.
