import random
from pathlib import Path

import pandas as pd

from common import get_spark
from src.queries import QUERIES
from src.executor import execute_workload
from src.policies import FIFO, CostSJF, CostHeavyLimit, HRRN, HRRNHeavyLimit

ESTIMATES_PATH = Path("data/query_estimates.csv")
OUTPUT_PATH = Path("results/real_spark_per_job_results.csv")

CAPACITY = 2
REPEATS = 3
WORKLOADS = ("staggered", "burst", "random")


def load_jobs(workload, repeat, estimates):
    rng = random.Random(1000 + repeat)
    rows = estimates.to_dict("records")
    arrivals = []

    if workload == "staggered":
        arrivals = [i * 0.5 for i in range(len(rows))]
    elif workload == "burst":
        arrivals = [0.0] * len(rows)
    else:
        arrivals = sorted(rng.uniform(0, 5) for _ in rows)

    jobs = []
    for i, (row, arrival) in enumerate(zip(rows, arrivals), start=1):
        jobs.append({
            "job_id": f"J{i:02d}",
            "query_name": row["query_name"],
            "arrival_time": arrival,
            "est_cost": float(row["est_cost"]),
            "heavy": str(row["heavy"]).strip().lower() == "true",
        })
    return jobs


def make_policies():
    return [
        ("FIFO", FIFO()),
        ("CostSJF", CostSJF(aging=0.5)),
        ("CostHeavyLimit", CostHeavyLimit(aging=0.5, heavy_limit=1)),
        ("HRRN", HRRN()),
        ("HRRNHeavyLimit", HRRNHeavyLimit(heavy_limit=1)),
    ]


def main():
    estimates = pd.read_csv(ESTIMATES_PATH).sort_values("query_name")
    spark = get_spark(app="real-spark-scheduler-experiments")
    all_records = []

    def run_query(job):
        sql, _tables = QUERIES[job["query_name"]]
        spark.sql(sql).collect()

    try:
        for workload in WORKLOADS:
            for repeat in range(1, REPEATS + 1):
                jobs = load_jobs(workload, repeat, estimates)

                # Each policy receives the same jobs and arrival times.
                for policy_name, policy in make_policies():
                    print(
                        f"Running workload={workload}, repeat={repeat}, "
                        f"policy={policy_name}",
                        flush=True,
                    )
                    records = execute_workload(
                        jobs,
                        query_runner=run_query,
                        policy=policy,
                        capacity=CAPACITY,
                        policy_name=policy_name,
                        workload_name=workload,
                        repeat=repeat,
                    )
                    all_records.extend(records)

                    # Save progressively in case a later run fails.
                    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(all_records).to_csv(OUTPUT_PATH, index=False)

        print(f"\nSaved {len(all_records)} records to {OUTPUT_PATH}")
        failures = sum(bool(row["error"]) for row in all_records)
        print(f"Query failures: {failures}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
