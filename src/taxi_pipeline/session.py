"""The one place a SparkSession is created."""

import os
import sys

from pyspark.sql import SparkSession

from taxi_pipeline.config import SparkSettings


def create_spark(settings: SparkSettings, app_name: str = "nyc-taxi-pipeline") -> SparkSession:
    # Workers must use the interpreter of this environment, not whatever "python3" is on PATH.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master(settings.master)
        .appName(app_name)
        .config("spark.driver.memory", settings.driver_memory)
        .config("spark.sql.shuffle.partitions", settings.shuffle_partitions)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    java = spark.sparkContext._jvm.System.getProperty("java.version")
    if int(java.split(".")[0]) != settings.required_java:
        spark.stop()
        raise RuntimeError(
            f"Spark is running on Java {java}; this project requires Java {settings.required_java}. "
            "Set JAVA_HOME to a matching JDK."
        )
    return spark
