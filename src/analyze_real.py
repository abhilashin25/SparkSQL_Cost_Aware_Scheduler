import pandas as pd

RESULTS = "results/real_spark_per_job_results.csv"
ESTIMATES = "data/query_estimates.csv"

#load and combine the two files
def load():
  jobs = pd.read_csv(RESULTS)
  est = pd.read_csv(ESTIMATES)[["query_name", "actual_runtime_s"]]
  jobs = jobs.merge(est,on="query_estimates", how="left")
  jobs["exec"] = jobs["finish"] - jobs["start"]
  return jobs

#heavy overlap
def count_heavy_overlaps(run):
  """How many pairs of heavy queries ran at the same time in one run """
  heavy = run[run["heavy"]]
  times = list(zip(heavu["start"], heavy["finish"]))
  pairs = 0
  for i in range(len(times)):
    for j in range(i + 1, len(times)):
      s1, f1 = times[i]
      s2, f2 = times[j]
      if max(s1, s2) < min(f1, f2) - 1e-6:
        pairs += 1
  return pairs

def check_overlap(jobs):
  rows = []
  for(policy, workload, repeat), run in jobs.groupby(["policy", "workload", "repeat"]):
    rows.append({"policy":policy, "workload": workload, "repeat": repeat,
                "heavy_overlap_pairs": count_heavy_overlaps(run)})
  df = pd.DataFrame(rows)
  return df.groupby("policy")["heavy_overlap_pairs"].sum()

#heavy slowdown
def check_slowdown(jobs):
  heavy = jobs[jobs["heavy"]].copy()
  heavy["slowdown"] = heavy["exec"] / heavy["actual_runtime_s"]
  return heavy.groupby("policy")[["slowdown", "exec"]].mean().round(2)

def main():
  jobs = load()
  overlap = check_overlap(jobs)
  slowdown = check_slowdown(jobs)
  print("Heavy-heavy overlapping pairs (all runs):")
  print(overlap)
  print("\nHeavy query slowdown(real exec / isolated runtime):")
  print(slowdown)
  overlap.to_csv("result/metrics/heavy_overlap.csv")
  slowdown.to_csv("results/metrics/heavy_slowdown.csv")

if __name__ == "main":
  main()
  
