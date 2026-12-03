"""
features.py  (Member 2)
Turn one SQL query into a row of numeric plan features (no execution needed).

Source 1: the PHYSICAL plan text (what Spark will actually run): joins, shuffles, scans...
Source 2: the OPTIMIZED logical plan statistics (needs ANALYZE TABLE + cbo.enabled):
          estimated output rows/bytes after filters and joins.
Source 3: input table sizes from the catalog.
"""
import math
import re

# ---- physical-plan patterns -------------------------------------------------
PATTERNS = {
    "n_broadcast_joins": r"\bBroadcastHashJoin\b",
    "n_sortmerge_joins": r"\bSortMergeJoin\b",
    "n_shuffledhash_joins": r"\bShuffledHashJoin\b",
    "n_nested_loop_joins": r"\b(?:BroadcastNestedLoopJoin|CartesianProduct)\b",
    # shuffles = Exchange nodes that are NOT broadcasts and NOT reused copies
    "n_exchange": r"(?<![A-Za-z])Exchange (?:hashpartitioning|rangepartitioning|roundrobinpartitioning|SinglePartition)",
    "n_broadcast_exchange": r"\bBroadcastExchange\b",
    "n_scans": r"\b(?:File)?Scan (?:parquet|orc|csv|json)",
    "n_filters": r"\bFilter \(",
    "n_pushed_filters": r"PushedFilters: \[(?!\])",
    "n_aggregates": r"\b(?:HashAggregate|SortAggregate|ObjectHashAggregate)\b",
    "n_sorts": r"\bSort \[",
}

ALL_FEATURES = [
    "n_joins", "n_broadcast_joins", "n_sortmerge_joins", "n_shuffledhash_joins",
    "n_nested_loop_joins", "n_exchange", "n_broadcast_exchange", "n_scans",
    "n_filters", "n_pushed_filters", "n_aggregates", "n_sorts", "n_tables",
    "log_input_bytes", "log_input_rows", "log_est_out_rows", "log_est_out_bytes",
]

# Smaller set: less overfitting when you only have ~20-30 queries
CORE_FEATURES = [
    "n_sortmerge_joins", "n_broadcast_joins", "n_exchange", "n_scans",
    "n_aggregates", "log_input_bytes", "log_est_out_rows",
]


def parse_plan_text(plan_text):
    """Count operators in the physical plan string. Pure Python, easy to unit-test."""
    f = {k: len(re.findall(p, plan_text)) for k, p in PATTERNS.items()}
    f["n_joins"] = (f["n_broadcast_joins"] + f["n_sortmerge_joins"]
                    + f["n_shuffledhash_joins"] + f["n_nested_loop_joins"])
    return f


def _to_float(x):
    return float(str(x))  # Scala BigInt -> str -> float


def _stats(df):
    """(size_bytes, row_count or nan) from the optimized logical plan."""
    st = df._jdf.queryExecution().optimizedPlan().stats()
    size = _to_float(st.sizeInBytes())
    rc = st.rowCount()  # Scala Option[BigInt]
    rows = _to_float(rc.get()) if rc.isDefined() else float("nan")
    return size, rows


def _plan_text(df):
    return df._jdf.queryExecution().executedPlan().toString()


def _log(x):
    return math.log1p(x) if x == x else float("nan")  # keep NaN as NaN


def extract_features(spark, sql, tables=()):
    df = spark.sql(sql)
    feats = parse_plan_text(_plan_text(df))

    out_bytes, out_rows = _stats(df)
    feats["log_est_out_bytes"] = _log(out_bytes)
    feats["log_est_out_rows"] = _log(out_rows)

    if isinstance(tables, str):
        tables = [tables]
    in_bytes, in_rows = 0.0, 0.0
    for t in tables:
        b, r = _stats(spark.table(t))
        in_bytes += b
        in_rows += 0.0 if r != r else r
    feats["n_tables"] = len(tables)
    feats["log_input_bytes"] = _log(in_bytes)
    feats["log_input_rows"] = _log(in_rows) if in_rows > 0 else float("nan")
    return {k: feats[k] for k in ALL_FEATURES}


def explain_text(spark, sql):
    """For your own reading / report figure: formatted physical plan."""
    return spark.sql(sql)._jdf.queryExecution().explainString(
        spark._jvm.org.apache.spark.sql.execution.ExplainMode.fromString("formatted"))


if __name__ == "__main__":
    sample = """
*(5) HashAggregate(keys=[c_region#1], functions=[sum(amount#9)])
+- Exchange hashpartitioning(c_region#1, 8), ENSURE_REQUIREMENTS, [id=#40]
   +- *(4) HashAggregate(keys=[c_region#1], functions=[partial_sum(amount#9)])
      +- *(4) SortMergeJoin [cust_id#2], [cust_id#7], Inner
         :- *(1) Sort [cust_id#2 ASC NULLS FIRST], false, 0
         :  +- Exchange hashpartitioning(cust_id#2, 8), ENSURE_REQUIREMENTS, [id=#20]
         :     +- *(1) Filter (isnotnull(cust_id#2) AND (c_region#1 = EU))
         :        +- FileScan parquet db.customers[cust_id#2,c_region#1] PushedFilters: [IsNotNull(cust_id), EqualTo(c_region,EU)]
         +- *(3) Sort [cust_id#7 ASC NULLS FIRST], false, 0
            +- Exchange hashpartitioning(cust_id#7, 8), ENSURE_REQUIREMENTS, [id=#30]
               +- *(2) FileScan parquet db.orders[cust_id#7,amount#9] PushedFilters: []
"""
    print(parse_plan_text(sample))
