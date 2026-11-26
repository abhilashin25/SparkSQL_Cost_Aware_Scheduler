import random
import pandas as pd
from simulator import simulate
from policies import FIFO, CostSJF, CostHeavyLimit, HRRN, HRRNHeavyLimit

#queries running at the same time
CAPACITY = 2 
#5 different random workloads
SEEDS  = [1,2,3,4,5]
#queries per workload
N_JOBS = 20
#aging values to compare
AGINGS = [0,0.25,0.5,1.0]

# load Jala's data
def load_queries(path):
    df = pd.read_csv(path)
    queries = []
    for _, r in df.iterrows():
        queries.append({
            "query_name" : r["query_name"],
            "est_cost" : float(r["est_cost"]),
            "heavy" : bool(r["heavy"]),
            "runtime" : float(r["actual_runtime_s"])
        })
    return queries

#make a random workload
def make_workload(queries, seed):
    #same seed -> same workload
    rng = random.Random(seed) 
    picked = [rng.choice(queries) for _ in range(N_JOBS)]
    total = sum(q["runtime"] for q in picked)
    #arrivals close enough that queues form
    window = total / CAPACITY * 0.5

    jobs, runtimes = [], {}
    arrivals = sorted(rng.uniform(0, window) for _ in range(N_JOBS))
    for i, (q, t) in enumerate(zip(picked, arrivals), start = 1):
        job_id = f"Q{i:02d}"
        jobs.append({"job_id": job_id, "query_name": q["query_name"], "sql":"",
                     "arrival_time":t, "est_cost":q["est_cost"], "heavy":q["heavy"]})
        runtimes[job_id] = q["runtime"]
    return jobs, runtimes

# the policies to compare
def all_settings():
    settings = [("FIFO",None, FIFO()),
                ("HRRN", None, HRRN()),
                ("HRRNHeavyLimit", None, HRRNHeavyLimit(heavy_limit=1))]
    for a in AGINGS:
        settings.append(("CostSJF", a, CostSJF(aging=a)))
        settings.append(("CostHeavyLimit", a, CostHeavyLimit(aging=a, heavy_limit=1)))
    return settings

# run everything and save
def main():
    queries = load_queries("data/query_estimates.csv")
    results = []
    for seed in SEEDS:
        jobs, runtimes = make_workload(queries, seed)
        for name, aging, policy in all_settings():
            rows, metrics = simulate(policy, jobs, runtimes, capacity = CAPACITY)
            results.append({"policy" : name, "aging": aging, "seed":seed, **metrics})

    df = pd.DataFrame(results)
    df.to_csv("results/tuning_result.csv", index=False)
    summary = df.groupby(["policy", "aging"], dropna=False)[
        ["mean_response", "makespan", "max_wait"]
    ].mean().round(3)
    print(summary)

if __name__ == "__main__":
    main()


