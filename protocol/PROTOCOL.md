# Final evaluation protocol

Written before any file for July to October 2026 was downloaded. `freeze.json` records the SHA-256 of every file that
can influence the result. The code refuses to process or read the test months if one of them changes.

## What is fixed

| Item | Value |
|---|---|
| Test months | 2026-07 to 2026-10, opened once |
| Target | `adjusted_pickup_count` per zone and hour of the next day |
| Zones | The 50 zones in `data/modeling_zones.json`, ranked on 2024-01 to 2025-12 |
| Data rules | Cleaning, reversal links, clock-change and quality rules of the pipeline, unchanged |
| Features | `taxi_forecast/features.py`, unchanged |
| Models | B0, B1, B2, B3, M1-interactions, M2-interactions and M3-depth7 in `taxi_forecast/models.py` |
| Adopted model | M3-depth7: 60 trees, depth 7, step 0.1, no cluster ID |
| Zone groups | `zone_clusters.json`: K = 3, `split-root`, computed on 2024-01 to 2025-12 |

## Procedure

1. Process each test month with the pipeline. A month that fails a quality check is reported, not repaired by new rules.
2. Rolling origin with monthly retraining: July is forecast by models trained on all rows before 1 July, August by models
   trained on all rows before 1 August, and so on. Within a month the model is fixed and its lags advance each day.
3. Negative predictions are scored as zero. Their share is reported before clipping.
4. Metrics: MAE (primary), RMSE, WAPE, bias.
5. 95% intervals: 5,000 bootstrap samples of whole calendar weeks, seed 42. With about 18 weeks they are approximate.

## Comparisons decided in advance

- **Primary:** M3 against B1, the strongest baseline of the validation period. M3 is confirmed if its MAE is lower and
  the 95% interval of the improvement is above zero.
- **Secondary:** M3 against M2, M2 against B1, and M3 against whichever baseline turns out strongest in the test months.
- Errors by month, zone, hour, day type and zone group.
- Zone groups: each new month is clustered again with the same method and K, and compared by adjusted Rand index.

## After opening

No model, feature, setting, zone or group is changed because of the test results, and every result is reported,
including unfavourable ones.
