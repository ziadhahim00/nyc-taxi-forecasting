# NYC taxi: monthly Spark pipeline, next-day forecasts and zone patterns

A PySpark project that turns monthly New York yellow taxi files into validated Parquet, forecasts the next day's pickups
for each zone and hour, and groups zones by when they are busy.

- **127.8 million records processed** over 34 months, with incremental updates and quality checks on every month.
- **16.1% lower forecast error than the strongest simple baseline** on a sealed four-month test (95% interval 7.2% to
  24.5%). Gradient-boosted trees missed by 14.3 trips per zone and hour on average, a WAPE of 15.5%.

**Built with** Python, PySpark, Spark MLlib, Parquet and pytest.

> The forecasts are a **historical simulation**, not a live service: the city publishes trips weeks later. Performance
> figures come from **one cloud machine** with 4 virtual cores and 15 GB of memory, not from a cluster.

![Architecture](docs/architecture.svg)

## What is in it

- **Incremental updates that can be trusted.** Each month carries a manifest with the SHA-256 of its input, settings and
  code. Unchanged months are skipped, one changed month takes about 20 to 30 seconds, and a rebuild from raw files gives
  identical content.
- **Nothing disappears silently.** Rejected rows are quarantined with a reason, suspected reversal records are linked
  to the trip they mirror, and 14 checks run on every month: 12 can block publication and 2 only warn.
- **A table fit for time series.** Every zone has every hour, with true zeros, source gaps and clock changes kept apart.
- **Forecasts tested like forecasts.** Rolling origin, monthly retraining, simple baselines, and a final test period that
  the code refuses to open until every setting is frozen.
- **Honest negative results.** Zone groups turned out stable and easy to interpret, but did not improve the best model.

## Data processed

| | 34 months, January 2024 to October 2026 |
|---|---:|
| Source records | 127,837,815 |
| Accepted | 127,526,373 |
| Quarantined | 311,442 (0.24%) |
| Suspected reversals, linked and kept | 1,586,416 (1.24%) |
| Adjusted pickups | 125,939,957 |
| Rows in the zone and hour table | 6,532,920 |
| Raw Parquet | 2.2 GB |

## Forecast results

Final test on July to October 2026: 147,600 predictions per model, 50 zones that hold 92.5% of 2024-2025 pickups. All
settings were frozen before these months were downloaded ([protocol](protocol/PROTOCOL.md),
[hashes](protocol/freeze.json)).

| Model | MAE (95% interval) | RMSE | WAPE | Bias |
|---|---:|---:|---:|---:|
| B0 mean of zone and hour | 27.27 (26.2 to 28.4) | 46.00 | 29.5% | +1.0% |
| B1 mean of zone, hour and weekday | 18.54 (17.3 to 20.1) | 31.46 | 20.0% | +1.2% |
| B2 same hour last week | 18.49 (16.8 to 20.5) | 32.33 | 20.0% | -1.0% |
| B3 mean of the last four weeks | 17.03 (15.0 to 19.6) | 29.56 | 18.4% | -1.7% |
| M1 linear regression | 15.10 (14.2 to 16.1) | 25.04 | 16.3% | -1.2% |
| M2 Poisson regression | 14.40 (13.5 to 15.4) | 24.82 | 15.6% | -1.1% |
| **M3 gradient-boosted trees** | **14.29** (13.5 to 15.2) | **23.78** | **15.5%** | **-0.6%** |

Lower is better. MAE and RMSE are trips per zone and hour, WAPE is total error divided by total pickups, and bias is
the total over- or under-forecast. The comparison named in advance, M3 against B1, gives a 22.9% lower error (95%
interval 17.5% to 28.4%). B3 turned out to be the strongest baseline in these months, and against it the gain is 16.1%
(7.2% to 24.5%).

![Error by month](reports/final/month_error.png)

**M3 and M2 are practically tied.** The difference is 0.8%, with an interval from -0.5% to 2.1%. M2 has the lower
error in 36 of the 50 zones, while M3 is better in the largest ones and has the lower RMSE. M2 trains in 44 seconds
against 94 and needs 2.9 GB against 4.9 GB, so it is a sensible choice where cost matters. More tables are in
[`reports/final`](reports/final).

## Zone patterns

K-Means on the square root of each zone's hourly shares, with K = 3, separates daytime, evening and late-night zones.
Clustering all four test months together reproduced the frozen groups exactly, and single months agreed with an adjusted
Rand index of 0.89 to 0.96. The groups describe *when* a zone is busy, not how busy it is.

![Hourly profile of each group](reports/zones/cluster_profiles.png)

## Performance

| Measurement | Result |
|---|---|
| Aggregate 112.7 million rows | 7.4 s |
| Same 12-month job on 1, 2 and 4 virtual cores | 7.6, 3.8 and 2.6 s |
| Read one month by partition, against by timestamp | 25.9 MB, against 705 MB |
| Quality checks after splitting several `countDistinct` out of one query | 24.1 s to 6.6 s (one run each) |
| Rebuild 30 months, against update one | 9 min, against 28 s |
| Peak memory: trees, against the weekday baseline | 4.9 GB, against 1.9 GB |

Measured in a cloud container (Xeon at 2.30 GHz, 4 virtual cores, 15 GB of memory, 4 GB Spark driver) in Spark local
mode. Except where noted, medians of repeated runs are in [`benchmarks/results`](benchmarks/results).

## Setup

You need Python 3.11, Java 17, about 6 GB of disk and 8 GB of memory. On Windows, use WSL2.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock && pip install --no-deps -e .
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64      # wherever your JDK 17 is
pytest                                                   # synthetic data, no network
```

## Run

```bash
taxi run --month 2024-01                      # download and process one month
taxi run --month 2024-01 --through 2026-10    # a range; unchanged months are skipped
taxi status                                   # what is published
```

`--trip-file FILE.parquet --lookup-file taxi_zone_lookup.csv` runs offline, `--refresh` downloads again and compares
hashes, and `--force` rebuilds an unchanged month.

## Reproduce the results

```bash
taxi-final check                              # the frozen files are unchanged
taxi run --month 2024-01 --through 2026-10    # about 2.2 GB of downloads, then about 10 minutes
taxi select-zones                             # the same 50 zones
taxi-forecast validation --models B0 B1 B2 B3 M1-interactions M2-interactions M3-depth7
taxi-forecast final      --models B0 B1 B2 B3 M1-interactions M2-interactions M3-depth7
taxi-final clusters && taxi-final report      # writes reports/final
```

Model training takes about 25 minutes in total on the machine above. The seal compares every file listed in
`protocol/freeze.json`, so editing the code or settings closes the test months again; `taxi-final check` names the file.
TLC can revise its files, and a revised month can change the results slightly. `taxi-forecast development`,
`taxi-zones analyse`, `python -m taxi_forecast.report` and `python -m taxi_zones.report` rebuild the earlier studies.

## Layout

| Path | Content |
|---|---|
| `src/taxi_pipeline` | Ingestion, schema, cleaning, reversals, aggregation, checks, storage, manifest |
| `src/taxi_forecast` | Features, models B0-B3 and M1-M3, rolling-origin evaluation, metrics |
| `src/taxi_zones` | Hourly profiles, K-Means, stability, the cluster-in-model experiment |
| `src/taxi_final` | Freeze and final evaluation |
| `configs`, `protocol` | Settings; the frozen protocol, hashes and zone groups |
| `reports` | `validation` (January to June 2026), `zones`, `final` (July to October 2026) |
| `benchmarks`, `tests` | Measurements; 102 tests on synthetic data |
| `docs` | [Case study](docs/CASE_STUDY.md), [data reference](docs/DATA.md), diagram |

`data/` is created locally and is not part of the repository.

## Limits

- Pickups are recorded trips, not demand. A rider who found no taxi leaves no record.
- Linking a negative-fare record to the trip it mirrors is an inference. TLC does not document these records.
- The models know the calendar and recent counts, not weather or events. The worst validation days match snowstorms.
- The test covers four months of one year, so its intervals are approximate.
- Spark ran in local mode. Behaviour on a cluster is untested.

## Credits and licence

Extended from university coursework and developed with substantial help from an AI assistant (Claude), under the author's
direction and review. The code is released under the [MIT License](LICENSE).

Data: [NYC Taxi and Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
The data is not covered by the licence, and the project is not affiliated with TLC.
