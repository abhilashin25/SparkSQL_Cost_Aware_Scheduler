
from pathlib import Path
import sys

from pyspark.sql import SparkSession

PROJECT_ROOT = Path(__file__).resolve().parent

# Select dataset size: tiny, small, or large
SIZES = ("tiny", "small", "large")

if len(sys.argv) != 2 or sys.argv[1] not in SIZES:
    print("Usage: python register_tables.py [tiny|small|large]")
    sys.exit(1)

size = sys.argv[1]
database = f"scheduler_{size}"

# Keep the local Spark warehouse inside the project.
warehouse = PROJECT_ROOT / "spark-warehouse"

spark = (
    SparkSession.builder
    .appName("Member1TableRegistration")
    .master("local[2]")
    .config(
        "spark.sql.warehouse.dir",
        warehouse.resolve().as_uri()
    )
    .enableHiveSupport()
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

table_names = [
    "customers",
    "products",
    "orders",
    "order_items"
]

try:
    # Separate database for each dataset size
    spark.sql(f"CREATE DATABASE IF NOT EXISTS {database}")

    print(f"Registering {size} dataset...")

    for name in table_names:
        parquet_path = (
            PROJECT_ROOT / "data" / "generated"
            / size / name
        )

        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Missing Parquet data: {parquet_path}"
            )

        # Register existing Parquet files as a catalog table.
        # The table references the files without copying them.
        spark.sql(f"""
            CREATE TABLE IF NOT EXISTS {database}.{name}
            USING PARQUET
            LOCATION '{parquet_path.resolve().as_uri()}'
        """)

        # Collect optimizer statistics
        spark.sql(f"""
            ANALYZE TABLE {database}.{name}
            COMPUTE STATISTICS
        """)

        count = spark.table(
            f"{database}.{name}"
        ).count()

        print(f"{database}.{name}: {count} rows")

    # Verify saved table statistics
    print("\nCatalog statistics:")
    for name in table_names:
        rows = spark.sql(
            f"DESCRIBE EXTENDED {database}.{name}"
        ).collect()

        stats = [
            row.data_type
            for row in rows
            if row.col_name.strip() == "Statistics"
        ]

        print(f"{name}: {stats}")

    print("\nRegistration and analysis complete!")

finally:
    spark.stop()
