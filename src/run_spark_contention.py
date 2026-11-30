from pathlib import Path
import pandas as pd

from common import get_spark
from src.queries import QUERIES
from src.executor import execute_workload
from src.policies import FIFO

ESTIMATES = pd.read_csv("data/query_estimates.csv").set_index("query_name")

PAIRS = {
    "light_light": ["Q2_price_100", "Q4_Clothing"],
    "light_heavy": ["Q2_price_100", "Q9_price_90"],
    "heavy_heavy": ["Q9_price_90", "Q10_date_2026-04-01"],
}

def main():
    spark = get_spark(app="real-spark-contention-study")
    all_records = []

    try:
        for pair_type, query_names in PAIRS.items():
            for repeat in range(1, 4):
                print(f"Running pair={pair_type}, repeat={repeat}")

                jobs = []
                for i, name in enumerate(query_names, start=1):
                    row = ESTIMATES.loc[name]
                    jobs.append({
                        "job_id": f"J{i:02d}",
                        "query_name": name,
                        "arrival_time": 0,
                        "est_cost": float(row["est_cost"]),
                        "heavy": str(row["heavy"]).lower() == "true",
                    })

                def run_query(job):
                    sql, _tables = QUERIES[job["query_name"]]
                    spark.sql(sql).collect()

                records = execute_workload(
                    jobs,
                    query_runner=run_query,
                    policy=FIFO(),
                    capacity=2,
                    policy_name="FIFO",
                    workload_name=pair_type,
                    repeat=repeat,
                )

                for record in records:
                    record["pair_type"] = pair_type
                all_records.extend(records)

        output = Path("results/real_spark_contention_results.csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(all_records)
        df.to_csv(output, index=False)
        print(df.to_string(index=False))
        print(f"\nSaved {len(df)} records to {output}")
        print("Query failures:", df["error"].notna().sum())

    finally:
        spark.stop()

if __name__ == "__main__":
    main()
