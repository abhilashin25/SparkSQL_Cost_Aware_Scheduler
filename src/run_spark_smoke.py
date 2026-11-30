from pathlib import Path
import pandas as pd

from common import get_spark
from src.queries import QUERIES
from src.executor import execute_workload
from src.policies import FIFO

ESTIMATES = pd.read_csv("data/query_estimates.csv").set_index("query_name")

QUERY_NAMES = ["Q2_price_100", "Q1_London", "Q4_Clothing"]

def main():
    spark = get_spark(app="real-spark-smoke-test")

    jobs = []
    for i, name in enumerate(QUERY_NAMES, start=1):
        row = ESTIMATES.loc[name]
        jobs.append({
            "job_id": f"J{i:02d}",
            "query_name": name,
            "arrival_time": (i - 1) * 0.5,
            "est_cost": float(row["est_cost"]),
            "heavy": str(row["heavy"]).lower() == "true",
        })

    def run_query(job):
        sql, _tables = QUERIES[job["query_name"]]
        spark.sql(sql).collect()

    try:
        records = execute_workload(
            jobs,
            query_runner=run_query,
            policy=FIFO(),
            capacity=2,
            policy_name="FIFO",
            workload_name="spark_smoke",
            repeat=1,
        )

        output = Path("results/real_spark_smoke.csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(output, index=False)
        print(pd.DataFrame(records).to_string(index=False))
        print(f"\nSaved results to {output}")
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
