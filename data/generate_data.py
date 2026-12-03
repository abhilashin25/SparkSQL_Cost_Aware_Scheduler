
from pathlib import Path
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Make schema.py importable from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from schema import (
    CUSTOMERS_SCHEMA,
    PRODUCTS_SCHEMA,
    ORDERS_SCHEMA,
    ORDER_ITEMS_SCHEMA,
)


# Dataset sizes for testing and experiments
DATASET_SIZES = {
    "tiny": {
        "customers": 100,
        "products": 20,
        "orders": 500,
        "order_items": 1500
    },
    "small": {
        "customers": 10000,
        "products": 1000,
        "orders": 50000,
        "order_items": 150000
    },
    "large": {
        "customers": 100000,
        "products": 10000,
        "orders": 500000,
        "order_items": 1500000
    }
}

if len(sys.argv) != 2 or sys.argv[1] not in DATASET_SIZES:
    print("Usage: python data/generate_data.py [tiny|small|large]")
    sys.exit(1)

size = sys.argv[1]
config = DATASET_SIZES[size]

NUM_CUSTOMERS = config["customers"]
NUM_PRODUCTS = config["products"]
NUM_ORDERS = config["orders"]
NUM_ORDER_ITEMS = config["order_items"]

print(f"Generating {size} dataset...")


spark = (
    SparkSession.builder
    .appName("Member1DataGenerator")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Generate customers
customers = spark.range(NUM_CUSTOMERS).select(
    F.col("id").alias("customer_id"),
    F.concat(F.lit("Customer_"), F.col("id")).alias("name"),
    F.when(F.col("id") % 2 == 0, "London")
     .otherwise("Toronto").alias("city"),
    (F.col("id") % 50 + 18).cast("int").alias("age"),
)

# Generate products
products = spark.range(NUM_PRODUCTS).select(
    F.col("id").alias("product_id"),
    F.when(F.col("id") % 2 == 0, "Electronics")
     .otherwise("Clothing").alias("category"),
    (F.col("id") % 100 + 10).cast("double").alias("price"),
)

# Generate orders
orders = spark.range(NUM_ORDERS).select(
    F.col("id").alias("order_id"),
    (F.col("id") % NUM_CUSTOMERS).alias("customer_id"),
    F.date_add(F.lit("2026-01-01").cast("date"),
               (F.col("id") % 300).cast("int")).alias("order_date"),
    F.when(F.col("id") % 3 == 0, "Shipped")
     .otherwise("Pending").alias("status"),
)

# Generate order items
order_items = spark.range(NUM_ORDER_ITEMS).select(
    F.col("id").alias("item_id"),
    (F.col("id") % NUM_ORDERS).alias("order_id"),
    (F.col("id") % NUM_PRODUCTS).alias("product_id"),
    (F.col("id") % 5 + 1).cast("int").alias("quantity"),
)

# Verify generated data conforms to agreed schemas.
tables = {
    "customers": (customers, CUSTOMERS_SCHEMA),
    "products": (products, PRODUCTS_SCHEMA),
    "orders": (orders, ORDERS_SCHEMA),
    "order_items": (order_items, ORDER_ITEMS_SCHEMA),
}

output_dir = PROJECT_ROOT / "data" / "generated" / size

for name, (df, expected_schema) in tables.items():
    
    # Check that column names and data types match
    # without requiring identical nullable metadata.
    actual_columns = [
        (field.name, field.dataType)
        for field in df.schema.fields
    ]

    expected_columns = [
        (field.name, field.dataType)
        for field in expected_schema.fields
    ]

    assert actual_columns == expected_columns, (
        f"Schema mismatch for {name}: {df.schema}"
    )


    output_path = output_dir / name
    df.write.mode("overwrite").parquet(str(output_path))
    print(f"{name}: {df.count()} rows saved")

spark.stop()
print(f"\n{size.capitalize()} dataset generated successfully!")
