
"""
Spark SQL Scheduler — Member 1
Week 2: SQL Workload

Each entry follows the team interface:
QUERIES = {name: (sql, tables)}
"""

QUERIES = {}


def add_query(name, sql, tables):
    """Register one SQL query and its referenced tables."""
    QUERIES[name] = (sql.strip(), tables)


# Q1: Filter customers by city
# Intended complexity: Light
for city in ["London", "Toronto"]:
    add_query(
        f"Q1_{city}",
        f"""
        SELECT customer_id, name, city, age
        FROM scheduler_large.customers
        WHERE city = '{city}'
        """,
        ["customers"]
    )


# Q2: Filter products by price
# Intended complexity: Light
for threshold in [30, 70, 100]:
    add_query(
        f"Q2_price_{threshold}",
        f"""
        SELECT product_id, category, price
        FROM scheduler_large.products
        WHERE price > {threshold}
        """,
        ["products"]
    )


# Q3: Count orders by status
# Intended complexity: Light–Medium
for status in ["Shipped", "Pending"]:
    add_query(
        f"Q3_{status}",
        f"""
        SELECT status, COUNT(*) AS order_count
        FROM scheduler_large.orders
        WHERE status = '{status}'
        GROUP BY status
        """,
        ["orders"]
    )


# Q4: Average product price by category
# Intended complexity: Medium
for category in ["Electronics", "Clothing"]:
    add_query(
        f"Q4_{category}",
        f"""
        SELECT category, AVG(price) AS avg_price
        FROM scheduler_large.products
        WHERE category = '{category}'
        GROUP BY category
        """,
        ["products"]
    )



# Q5: Join customers with orders
# Intended complexity: Medium
for city in ["London", "Toronto"]:
    add_query(
        f"Q5_{city}",
        f"""
        SELECT
            c.city,
            COUNT(*) AS total_orders
        FROM scheduler_large.customers c
        JOIN scheduler_large.orders o
            ON c.customer_id = o.customer_id
        WHERE c.city = '{city}'
        GROUP BY c.city
        """,
        ["customers", "orders"]
    )


# Q6: Join orders with order items
# Intended complexity: Medium–Heavy
for status in ["Shipped", "Pending"]:
    add_query(
        f"Q6_{status}",
        f"""
        SELECT
            o.status,
            COUNT(*) AS total_items,
            SUM(oi.quantity) AS total_quantity
        FROM scheduler_large.orders o
        JOIN scheduler_large.order_items oi
            ON o.order_id = oi.order_id
        WHERE o.status = '{status}'
        GROUP BY o.status
        """,
        ["orders", "order_items"]
    )



# Q7: Product category sales analysis
# Intended complexity: Heavy
# Two-table join + aggregation + sorting
for min_quantity in [1, 3, 5]:
    add_query(
        f"Q7_quantity_{min_quantity}",
        f"""
        SELECT
            p.category,
            COUNT(*) AS item_records,
            SUM(oi.quantity) AS units_sold,
            SUM(p.price * oi.quantity) AS revenue
        FROM scheduler_large.order_items oi
        JOIN scheduler_large.products p
            ON oi.product_id = p.product_id
        WHERE oi.quantity >= {min_quantity}
        GROUP BY p.category
        ORDER BY revenue DESC
        """,
        ["order_items", "products"]
    )


# Q8: Customer order activity
# Intended complexity: Heavy
# Three-table join + aggregation
for min_age in [18, 35, 55]:
    add_query(
        f"Q8_age_{min_age}",
        f"""
        SELECT
            c.city,
            COUNT(DISTINCT o.order_id) AS order_count,
            SUM(oi.quantity) AS total_units
        FROM scheduler_large.customers c
        JOIN scheduler_large.orders o
            ON c.customer_id = o.customer_id
        JOIN scheduler_large.order_items oi
            ON o.order_id = oi.order_id
        WHERE c.age >= {min_age}
        GROUP BY c.city
        ORDER BY total_units DESC
        """,
        ["customers", "orders", "order_items"]
    )


# Q9: Full sales report
# Intended complexity: Very Heavy
# Four-table join + aggregation + sorting
# MERGE hints request sort-merge joins.
for min_price in [10, 50, 90]:
    add_query(
        f"Q9_price_{min_price}",
        f"""
        SELECT /*+ MERGE(c, o, oi, p) */
            c.city,
            p.category,
            COUNT(*) AS item_records,
            SUM(oi.quantity) AS total_units,
            SUM(p.price * oi.quantity) AS revenue
        FROM scheduler_large.customers c
        JOIN scheduler_large.orders o
            ON c.customer_id = o.customer_id
        JOIN scheduler_large.order_items oi
            ON o.order_id = oi.order_id
        JOIN scheduler_large.products p
            ON oi.product_id = p.product_id
        WHERE p.price >= {min_price}
        GROUP BY c.city, p.category
        ORDER BY revenue DESC
        """,
        ["customers", "orders", "order_items", "products"]
    )


# Q10: Date-filtered sales analysis
# Intended complexity: Very Heavy
# Four-table join + filtering + aggregation + sorting
for start_date in [
    "2026-01-01",
    "2026-04-01",
    "2026-07-01"
]:
    add_query(
        f"Q10_date_{start_date}",
        f"""
        SELECT /*+ MERGE(c, o, oi, p) */
            c.city,
            p.category,
            COUNT(DISTINCT o.order_id) AS orders_count,
            SUM(oi.quantity) AS units_sold,
            SUM(p.price * oi.quantity) AS revenue
        FROM scheduler_large.customers c
        JOIN scheduler_large.orders o
            ON c.customer_id = o.customer_id
        JOIN scheduler_large.order_items oi
            ON o.order_id = oi.order_id
        JOIN scheduler_large.products p
            ON oi.product_id = p.product_id
        WHERE o.order_date >= DATE '{start_date}'
        GROUP BY c.city, p.category
        ORDER BY revenue DESC
        """,
        ["customers", "orders", "order_items", "products"]
    )


def get_queries(size="large"):
    """
    Return query instances for the selected dataset size.

    size: tiny, small, or large
    """
    valid_sizes = ("tiny", "small", "large")

    if size not in valid_sizes:
        raise ValueError(
            f"Invalid dataset size: {size}"
        )

    return {
        name: (
            sql.replace(
                "scheduler_large",
                f"scheduler_{size}"
            ),
            tables
        )
        for name, (sql, tables) in QUERIES.items()
    }
