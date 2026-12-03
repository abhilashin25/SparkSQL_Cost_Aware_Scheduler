
from pathlib import Path
from pyspark.sql import SparkSession
from queries import get_queries

PROJECT_ROOT = Path(__file__).resolve().parent

spark = (
    SparkSession.builder
    .appName("TestSQLWorkload")
    .master("local[2]")
    .config(
        "spark.sql.warehouse.dir",
        (PROJECT_ROOT / "spark-warehouse").resolve().as_uri()
    )
    .enableHiveSupport()
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

sizes = ["tiny", "small", "large"]

passed = 0
failed = []

try:
    for size in sizes:
        queries = get_queries(size)
        print(f"\nTesting {size} dataset...")

        for name, (sql, tables) in queries.items():
            try:
                df = spark.sql(sql)

                # Consume the actual query output without
                # holding the entire result in memory.
                row_count = sum(
                    1 for _ in df.toLocalIterator()
                )

                print(
                    f"PASS: {name} "
                    f"({row_count} result rows)"
                )
                passed += 1

            except Exception as e:
                print(f"FAIL: {name} — {e}")
                failed.append((size, name, str(e)))

finally:
    spark.stop()

print("\n========== TEST SUMMARY ==========")
print(f"Passed: {passed}")
print(f"Failed: {len(failed)}")

if failed:
    for size, name, error in failed:
        print(f"{size} / {name}: {error}")
