# Case study: from two notebooks to one tested taxi data project

## The problem

New York publishes one Parquet file of yellow taxi trips per month. Two questions were worth answering with it: how many
pickups will each zone have in each hour of the next day, and which zones follow the same daily rhythm? Both need the
same thing first, which is a trustworthy table of pickups per zone and hour that can grow every month without starting
again.

The starting point was two course assignments on a single month. Moving to 34 months changed the problem from
analysis to engineering: files change after publication, columns change type, clocks change twice a year, and errors in
one month must not reach the others.

## Design decisions

**One table feeds everything.** Trips are reduced once to a complete table of zone, date and hour. Forecasting and
clustering read it, so they cannot disagree about what a pickup is.

**A month is the unit of work.** It is processed in a staging folder, checked, and swapped in whole. The manifest
holds the hash of the inputs, settings and code. When nothing changed, all months are confirmed in under a minute.

**Unknown is not zero.** A quiet hour is a zero. An hour that the clock skipped, or that the source lost, is null.
Models never train on a null and never read it as a quiet hour.

**Negative fares are investigated, not deleted.** Some records mirror an earlier trip with the opposite fare. Those
pairs are linked one to one, and the trip counts once in the adjusted total. Negative records without a partner stay,
because nothing proves the trip did not happen. 1,586,416 records were linked, 1.24% of all accepted records.

**No extra infrastructure.** One machine and monthly files do not justify a scheduler, a streaming system or a table
format. Plain Parquet and a small JSON manifest give the guarantees this project needs.

## Processing

127.8 million source records passed through the pipeline. 0.24% were quarantined, nearly all because the pickup zone
was "Unknown" or outside the city. Every month passed all 14 checks: 12 that block
publication and 2 that only warn.

An incremental build and a rebuild from raw files gave identical content for every month. Updating one month took about
28 seconds, against 9 minutes for 30 months.

## Performance

All figures come from one cloud container with 4 virtual cores, not from a cluster.

- **One distinct count per query mattered most.** Several `countDistinct` in one aggregation make Spark copy every row once
  per count. Running them as separate queries cut the quality checks from 24.1 to 6.6 seconds, in a single run of each
  version with identical output.
- **Layout beats tuning.** Reading a month through its partition touched 25.9 MB, against 705 MB when filtering by
  timestamp. Selecting 7 columns instead of all took 1.9 seconds, against 4.1.
- **Caching is not free.** For one read it was slower (0.97 against 0.63 seconds), and for eight reads it was faster (1.61
  against 3.10 seconds).
- **Scaling.** The same job took 7.56, 3.83 and 2.58 seconds on 1, 2 and 4 virtual cores.

## Forecasting

Seven methods were compared: four simple baselines, linear regression, Poisson regression and gradient-boosted trees.
Each month was forecast by models trained only on earlier months, and every feature was known before the forecast day
began. Settings were chosen on October to December 2025 and compared on January to June 2026.

On those validation months the trees (M3) had an average error of 15.6 trips per zone and hour, against 17.3 for the
best baseline, the average of the same zone, hour and weekday. That is 10.1% better, with a 95% interval of 6.0% to
14.3%.

### The final test

July to October 2026 stayed closed throughout development: the code raised an error on any attempt to process or read
those months. Before opening them, the protocol was written and the hashes of all code, settings, zones and groups were
stored. The primary comparison, M3 against that baseline, was also fixed in advance.

The result held. M3 averaged 14.3 trips of error per zone and hour, 22.9% below the baseline named in advance (interval
17.5% to 28.4%), and it won in all 18 weeks. That gain needs context: the weekday average covers more than two years and
adapts slowly, and it overshot July and August by 10% and 15%. The four-week average adapted faster and became the
strongest baseline. Against it, M3 was 16.1% better (7.2% to 24.5%).

The two best models were practically tied. M3 beat Poisson regression by 0.8%, with an interval that includes zero
(-0.5% to 2.1%). The advantage seen on validation, 2.3%, was not confirmed. M2 even had the lower error in 36 of 50
zones; M3 won overall through the largest zones and through fewer large misses, with an RMSE of 23.8 against 24.8. M3
stays the adopted model because that was decided before the test, and M2 is the cheaper alternative with nearly the
same accuracy.

![Average error of each model](../reports/final/model_error.png)

Where the errors are:

- **Month.** WAPE was 16.9%, 15.6%, 17.1% and 12.7% from July to October. September was hardest, when activity rose after the
  summer and recent history was a poor guide.
- **Hour.** WAPE is lowest from 10:00 to 16:00, near 13%, and highest at 04:00, near 30%, when counts are small.
- **Holidays.** WAPE was 26.9%, against 14.6% on working days. The baselines were near 46% or worse.
- **Zone.** M3 beat the best baseline of each zone in 49 of 50 zones; World Trade Center was the exception. In trips, the
  largest misses are at the two airports and in Midtown.
- **Group.** Late-night zones were hardest to forecast, 16.6% against 15.1% for daytime zones.
- **Day.** The worst day was 31 October 2026, a Saturday and Halloween. The second was 20 August, when the model
  forecast far fewer trips than were recorded. No cause was investigated for either.

![Error by hour of day](../reports/final/hour_error.png)

## Zone patterns

Volume hides rhythm: a busy zone and a quiet one can have the same daily shape. Each zone was therefore described by
the share of its pickups in each hour, for working days and weekends. Square roots of the shares keep the busiest
hours from dominating the distance. K-Means was run for K from 2 to 8 with 20 starting points each, on two years, on
every month and on every season.

K = 3 gave stable and readable groups on 2024-2025: 27 daytime, 17 evening and 6 late-night zones. On the sealed
months the same method gave exactly the same 50 assignments for the whole period. Single months agreed with an
adjusted Rand index of 0.89 to 0.96. October was the least stable: six daytime zones, among them Midtown Center, moved
towards the evening group. Penn Station followed the evening pattern in all four months, although its two-year profile
is daytime.

Would the groups help the forecast? They were added to the models in a separate experiment, recomputed inside each
training window. M3 did not change (0.01%), because it already knows the zone. Poisson regression improved by 1.1%. The
groups were kept as analysis and left out of the adopted model.

## What I would tell the next engineer

- A strong simple baseline is worth more than a complicated comparison. The weekday average is hard to beat.
- The choice of baseline can change the story. Quoting only 23% would have been true and misleading, so the 16% is reported
  beside it.
- A sealed test needs a mechanism, not a promise. Code that refuses to open the data removes the temptation.
- The next useful step is weather, since the worst validation days match snowstorms. It must be judged on new months,
  because this test has been used.

## Limits

Pickups are not demand. Reversal links are inferred. The test covers four months. Spark ran on one machine. The
forecasts are simulated on historical data, because the source is published weeks later.