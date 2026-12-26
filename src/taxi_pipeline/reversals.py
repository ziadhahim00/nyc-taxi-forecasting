"""Recognise records that look like the financial reversal of a trip already in the file.

TLC does not document these records. They are inferred: a row with a negative fare and total that mirrors, to the
cent, a positive row of the same vendor, pickup time, drop-off time, pickup zone and distance. The drop-off zone is
not compared, because about one reversal in eight carries a different one. A negative amount alone proves nothing,
so a negative row without its own positive partner is counted as an ordinary trip.
"""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

TRIP = ["vendor_id", "pickup_ts", "dropoff_ts", "zone_id", "trip_distance", "cents"]


def link_reversals(trips: DataFrame) -> DataFrame:
    """Return source_row, pickup_ts, zone_id and `reversal_of_row`.

    `reversal_of_row` is the source row of the one trip this record reverses, or null. Pairing is strictly one to
    one: within identical trips the n-th reversal takes the n-th original, and surplus reversals stay unlinked.
    """
    amounts = trips.withColumn("cents", F.abs("fare_cents"))
    negative = amounts.where((F.col("fare_cents") < 0) & (F.col("total_cents") < 0))
    positive = amounts.where((F.col("fare_cents") > 0) & (F.col("total_cents") >= 0))
    # Reversals are about 1% of rows, so only their partners need to be shuffled.
    partners = positive.join(F.broadcast(negative.select(TRIP).distinct()), TRIP, "left_semi")

    order = Window.partitionBy(TRIP).orderBy("source_row")
    reversals = negative.select(*TRIP, "source_row").withColumn("nth", F.row_number().over(order))
    originals = partners.select(*TRIP, F.col("source_row").alias("reversal_of_row")).withColumn(
        "nth", F.row_number().over(order.orderBy("reversal_of_row"))
    )
    links = reversals.join(originals, [*TRIP, "nth"]).select("source_row", "reversal_of_row")
    return trips.select("source_row", "pickup_ts", "zone_id").join(F.broadcast(links), "source_row", "left")
