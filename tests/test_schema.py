
from schema import (
    CUSTOMERS_SCHEMA,
    PRODUCTS_SCHEMA,
    ORDERS_SCHEMA,
    ORDER_ITEMS_SCHEMA,
)

print("CUSTOMERS:")
print(CUSTOMERS_SCHEMA.simpleString())

print("\nPRODUCTS:")
print(PRODUCTS_SCHEMA.simpleString())

print("\nORDERS:")
print(ORDERS_SCHEMA.simpleString())

print("\nORDER ITEMS:")
print(ORDER_ITEMS_SCHEMA.simpleString())

print("\nAll four schemas loaded successfully!")
