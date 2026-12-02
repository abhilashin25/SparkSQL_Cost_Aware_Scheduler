from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("results/per_job_results.csv")
DEFAULT_METRICS_DIR = Path("results/metrics")
DEFAULT_CHARTS_DIR = Path("results/charts")


def load_results_csv(csv_path: Path) -> pd.DataFrame:
  """Load a per-job results CSV and validate/normalize required columns."""
  df = pd.read_csv(csv_path)

  # Support common column aliases just in case a CSV uses slightly different names
  rename_map: dict[str, str] = {}
  if "wait_time" in df.columns and "wait" not in df.columns:
    rename_map["wait_time"] = "wait"
  if "response_time" in df.columns and "response" not in df.columns:
    rename_map["response_time"] = "response"
  if "is_heavy" in df.columns and "heavy" not in df.columns:
    rename_map["is_heavy"] = "heavy"
  if rename_map:
    df = df.rename(columns=rename_map)

  required = {"policy", "workload", "arrival", "start", "finish"}
  missing = required - set(df.columns)
  if missing:
    raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")

  if "repeat" not in df.columns:
    df["repeat"] = 0

  return df


def normalize_heavy_mask(df: pd.DataFrame) -> np.ndarray:
  """Return a boolean array indicating heavy queries; defaults to False if absent."""
  if "heavy" not in df.columns:
    return np.zeros(len(df), dtype=bool)

  series = df["heavy"]
  if series.dtype == bool:
    return series.to_numpy(dtype=bool)
  if pd.api.types.is_numeric_dtype(series):
    return (series.fillna(0).to_numpy(dtype=float) != 0)

  parsed = (
      series.astype(str)
      .str.strip()
      .str.lower()
      .isin({"true", "1", "yes", "heavy"})
  )
  return parsed.to_numpy(dtype=bool)


def compute_heavy_overlap_ratio(
    starts: np.ndarray, finishes: np.ndarray, is_heavy: np.ndarray
) -> float:
  """Fraction of heavy-query active time during which >= 2 heavy queries overlap."""
  h_starts = starts[is_heavy]
  h_finishes = finishes[is_heavy]
  if len(h_starts) < 2:
    return 0.0

  times = np.concatenate([h_starts, h_finishes])
  deltas = np.concatenate([
      np.ones(len(h_starts), dtype=int),
      -np.ones(len(h_finishes), dtype=int),
  ])

  # Process finishes (-1) before starts (+1) when timestamps are equal
  order = np.lexsort((deltas, times))
  times = times[order]
  deltas = deltas[order]

  active_after = np.cumsum(deltas)
  dt = np.diff(times)
  pos = dt > 0
  if not np.any(pos):
    return 0.0

  dt = dt[pos]
  active = active_after[:-1][pos]

  total_heavy_active = float(dt[active >= 1].sum())
  if total_heavy_active <= 0.0:
    return 0.0

  overlap_active = float(dt[active >= 2].sum())
  return overlap_active / total_heavy_active


def compute_job_level_metrics(df: pd.DataFrame) -> pd.DataFrame:
  """Compute wait, service, response time, slowdown, and normalized heavy flag."""
  out = df.copy()
  out["heavy_flag"] = normalize_heavy_mask(out)
  out["wait"] = out["start"] - out["arrival"]
  out["service"] = out["finish"] - out["start"]
  out["response"] = out["finish"] - out["arrival"]
  out["slowdown"] = np.where(
      out["service"] > 0,
      out["response"] / out["service"],
      np.nan,
  )
  return out


def compute_per_run_metrics(df: pd.DataFrame) -> pd.DataFrame:
  """Aggregate job rows into one metric row per (policy, [aging], workload, repeat)."""
  jobs = compute_job_level_metrics(df)
  group_cols = ["policy"]
  if "aging" in jobs.columns:
    group_cols.append("aging")
  group_cols.extend(["workload", "repeat"])

  rows: list[dict[str, object]] = []
  for keys, grp in jobs.groupby(group_cols, dropna=False, sort=False):
    if not isinstance(keys, tuple):
      keys = (keys,)
    key_dict = dict(zip(group_cols, keys))

    arrivals = grp["arrival"].to_numpy(dtype=float)
    starts = grp["start"].to_numpy(dtype=float)
    finishes = grp["finish"].to_numpy(dtype=float)
    waits = grp["wait"].to_numpy(dtype=float)
    responses = grp["response"].to_numpy(dtype=float)
    slowdowns = grp["slowdown"].to_numpy(dtype=float)
    heavy_mask = grp["heavy_flag"].to_numpy(dtype=bool)

    makespan = float(finishes.max() - arrivals.min())
    heavy_slow = slowdowns[heavy_mask]
    heavy_slow = heavy_slow[~np.isnan(heavy_slow)]

    row: dict[str, object] = {
        **key_dict,
        "makespan": makespan,
        "mean_response": float(np.mean(responses)),
        "p95_response": float(np.percentile(responses, 95)),
        "mean_wait": float(np.mean(waits)),
        "p95_wait": float(np.percentile(waits, 95)),
        "mean_slowdown": float(np.nanmean(slowdowns)),
        "heavy_mean_slowdown": (
            float(np.mean(heavy_slow)) if len(heavy_slow) > 0 else np.nan
        ),
        "heavy_overlap_ratio": compute_heavy_overlap_ratio(
            starts, finishes, heavy_mask
        ),
    }
    rows.append(row)

  return pd.DataFrame(rows)


def summarize_by_policy(per_run: pd.DataFrame) -> pd.DataFrame:
  """Compute mean and std across workloads/repeats for each policy (and aging)."""
  group_cols = ["policy"]
  if "aging" in per_run.columns:
    group_cols.append("aging")

  metrics = [
      "makespan",
      "mean_response",
      "p95_response",
      "mean_wait",
      "p95_wait",
      "mean_slowdown",
      "heavy_mean_slowdown",
      "heavy_overlap_ratio",
  ]
  agg_spec = {col: ["mean", "std"] for col in metrics}
  summary = per_run.groupby(group_cols, dropna=False, as_index=False).agg(
      agg_spec
  )
  summary.columns = [
      f"{col}_{stat}" if stat else col for col, stat in summary.columns
  ]
  return summary.round(4)


def make_policy_labels(summary: pd.DataFrame) -> list[str]:
  if "aging" in summary.columns:
    return [
        f"{row.policy}\n(aging={row.aging})"
        if pd.notna(row.aging)
        else str(row.policy)
        for row in summary.itertuples()
    ]
  return [str(p) for p in summary["policy"]]


def generate_charts(summary: pd.DataFrame, charts_dir: Path) -> list[Path]:
  """Generate bar charts with error bars for key evaluation metrics."""
  charts_dir.mkdir(parents=True, exist_ok=True)
  labels = make_policy_labels(summary)
  x = np.arange(len(labels))

  specs = [
      ("makespan_mean", "makespan_std", "Makespan (s)", "eval_makespan.png"),
      (
          "mean_response_mean",
          "mean_response_std",
          "Mean Response Time (s)",
          "eval_mean_response.png",
      ),
      (
          "p95_response_mean",
          "p95_response_std",
          "P95 Response Time (s)",
          "eval_p95_response.png",
      ),
      (
          "mean_wait_mean",
          "mean_wait_std",
          "Mean Wait Time (s)",
          "eval_mean_wait.png",
      ),
      (
          "heavy_mean_slowdown_mean",
          "heavy_mean_slowdown_std",
          "Heavy Query Slowdown",
          "eval_heavy_slowdown.png",
      ),
      (
          "heavy_overlap_ratio_mean",
          "heavy_overlap_ratio_std",
          "Heavy Overlap Ratio",
          "eval_heavy_overlap.png",
      ),
  ]

  saved: list[Path] = []
  for mean_col, std_col, ylabel, filename in specs:
    if mean_col not in summary.columns:
      continue
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = summary[mean_col].fillna(0).to_numpy(dtype=float)
    yerr = (
        summary[std_col].fillna(0).to_numpy(dtype=float)
        if std_col in summary.columns
        else np.zeros_like(y)
    )
    ax.bar(x, y, yerr=yerr, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by Policy")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    out_file = charts_dir / filename
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    saved.append(out_file)

  return saved


def evaluate(
    input_path: Path = DEFAULT_INPUT,
    metrics_dir: Path = DEFAULT_METRICS_DIR,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
) -> pd.DataFrame:
  metrics_dir.mkdir(parents=True, exist_ok=True)
  df = load_results_csv(input_path)
  per_run = compute_per_run_metrics(df)
  summary = summarize_by_policy(per_run)

  per_run.to_csv(metrics_dir / "per_run_evaluation.csv", index=False)
  summary.to_csv(metrics_dir / "evaluation_by_policy.csv", index=False)
  generate_charts(summary, charts_dir)
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description="Evaluate Spark SQL scheduler results.")
  parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
  parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
  parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
  args = parser.parse_args()

  summary = evaluate(
      input_path=args.input,
      metrics_dir=args.metrics_dir,
      charts_dir=args.charts_dir,
  )
  print(summary.to_string(index=False))


if __name__ == "__main__":
  main()
