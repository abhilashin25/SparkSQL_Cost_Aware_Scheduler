
from pathlib import Path

from pyspark.sql import SparkSession
from queries import QUERIES

root = Path(__file__).resolve().parent

spark = (
    SparkSession.builder
    .appName("CheckJoinPlans")
    .master("local[2]")
    .config(
        "spark.sql.warehouse.dir",
        (root / "spark-warehouse").resolve().as_uri()
    )
    .enableHiveSupport()
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    # Disable adaptive execution for inspecting the initial
    # physical plan consistently.
    spark.conf.set("spark.sql.adaptive.enabled", "false")

    for name in ["Q9_price_50", "Q10_date_2026-04-01"]:
        sql, _ = QUERIES[name]

        plan = spark.sql(sql)._jdf.queryExecution() \
            .executedPlan().toString()

        count = plan.count("SortMergeJoin")

        print(f"\n{name}")
        print(f"SortMergeJoin operators: {count}")

        for line in plan.splitlines():
            if "Join" in line:
                print(line.strip())

        if count == 0:
            print("WARNING: No SortMergeJoin found.")

finally:
    spark.stop()
