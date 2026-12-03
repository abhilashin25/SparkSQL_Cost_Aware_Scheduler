
from pyspark.sql import SparkSession

# Start Spark locally using 2 CPU cores
spark = (
    SparkSession.builder
    .appName("SparkSQLScheduler")
    .master("local[2]")
    .getOrCreate()
)

# Sample customer data
data = [
    (1, "Alice", "London"),
    (2, "Bob", "Toronto"),
    (3, "Charlie", "London")
]

# Create a Spark DataFrame
df = spark.createDataFrame(
    data,
    ["customer_id", "name", "city"]
)

# Register a temporary SQL view
df.createOrReplaceTempView("customers")

# Run an SQL query
result = spark.sql("""
    SELECT city, COUNT(*) AS total_customers
    FROM customers
    GROUP BY city
    ORDER BY city
""")

result.show()

# Stop Spark
spark.stop()
