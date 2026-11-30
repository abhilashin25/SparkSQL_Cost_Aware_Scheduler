"""Summarize per-job experiment results and plot mean response time."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


INPUT_PATH = Path("results/per_job_results.csv")
SUMMARY_PATH = Path("results/policy_summary.csv")
PLOT_PATH = Path("results/mean_response_comparison.png")


def main():
    df = pd.read_csv(INPUT_PATH)

    df["response"] = df["finish"] - df["arrival"]
    df["wait"] = df["start"] - df["arrival"]

    # Calculate metrics separately for each policy, aging setting, and workload.
    per_workload = (
        df.groupby(["policy", "aging", "workload"], dropna=False)
        .agg(
            mean_response=("response", "mean"),
            makespan=("finish", "max"),
            max_wait=("wait", "max"),
        )
        .reset_index()
    )

    # Average the workload-level metrics across the five seeds.
    summary = (
        per_workload.groupby(["policy", "aging"], dropna=False)
        .agg(
            mean_response=("mean_response", "mean"),
            mean_makespan=("makespan", "mean"),
            mean_max_wait=("max_wait", "mean"),
        )
        .reset_index()
        .round(4)
    )

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)

    # Plot mean response time, keeping aging settings distinct.
    labels = [
        f"{row.policy}\naging={row.aging}"
        if pd.notna(row.aging)
        else row.policy
        for row in summary.itertuples()
    ]
    plt.figure(figsize=(10,7))
    plt.bar(labels, summary["mean_response"])
    plt.ylabel("Mean response time (Seconds)")
    plt.title("Scheduling Policy")
    plt.title("Mean Response Time by Policy (5 Workload Seeds)")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=200)
    plt.close()

    print(f"Saved summary: {SUMMARY_PATH}")
    print(f"Saved chart:   {PLOT_PATH}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()