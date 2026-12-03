from pyspark.sql.types import (
    StructType,
    StructField,
    LongType,
    IntegerType,
    StringType,
    DoubleType,
    DateType,
)

# Customer information
CUSTOMERS_SCHEMA = StructType([
    StructField("customer_id", LongType(), False),
    StructField("name", StringType(), False),
    StructField("city", StringType(), False),
    StructField("age", IntegerType(), False),
])

# Products available for sale
PRODUCTS_SCHEMA = StructType([
    StructField("product_id", LongType(), False),
    StructField("category", StringType(), False),
    StructField("price", DoubleType(), False),
])

# Orders placed by customers
ORDERS_SCHEMA = StructType([
    StructField("order_id", LongType(), False),
    StructField("customer_id", LongType(), False),
    StructField("order_date", DateType(), False),
    StructField("status", StringType(), False),
])

# Products belonging to each order
ORDER_ITEMS_SCHEMA = StructType([
    StructField("item_id", LongType(), False),
    StructField("order_id", LongType(), False),
    StructField("product_id", LongType(), False),
    StructField("quantity", IntegerType(), False),
])
