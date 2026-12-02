from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("results/per_job_results.csv")
DEFAULT_METRICS_DIR = Path("results/metrics")
DEFAULT_CHARTS_DIR = Path("results/charts")


def load_results_csv(csv_path: Path) -> pd.DataFrame:
  """Load a per-job results CSV and validate/normalize required columns."""
  df = pd.read_csv(csv_path)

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
    return series.fillna(0).to_numpy(dtype=float) != 0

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
    valid_slow = slowdowns[~np.isnan(slowdowns)]
    heavy_slow = slowdowns[heavy_mask]
    heavy_slow = heavy_slow[~np.isnan(heavy_slow)]

    row: dict[str, object] = {
        **key_dict,
        "makespan": makespan,
        "mean_response": float(np.mean(responses)),
        "p95_response": float(np.percentile(responses, 95)),
        "mean_wait": float(np.mean(waits)),
        "p95_wait": float(np.percentile(waits, 95)),
        "mean_slowdown": (
            float(np.mean(valid_slow)) if len(valid_slow) > 0 else np.nan
        ),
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


def draw_architecture_diagram(out_path: Path) -> Path:
  """Render a clean flowchart showing how the system components interact."""
  fig, ax = plt.subplots(figsize=(12, 5.2))
  ax.set_xlim(0, 12)
  ax.set_ylim(0, 5.2)
  ax.axis("off")

  ax.text(
      6.0,
      4.85,
      "Cost- and Concurrency-Aware Spark SQL Scheduler Architecture",
      ha="center",
      va="center",
      fontsize=13,
      fontweight="bold",
      color="#1f2937",
  )

  phases = [
      (2.1, 4.35, "Phase 1: Offline Preparation", "#e0f2fe", "#0369a1"),
      (6.7, 4.35, "Phase 2: Live Scheduling Loop", "#fef3c7", "#b45309"),
      (10.55, 4.35, "Phase 3: Evaluation", "#dcfce7", "#15803d"),
  ]
  for cx, cy, label, bg, fg in phases:
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=fg,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=fg, lw=1.2),
    )

  boxes = [
      (
          0.4,
          2.55,
          3.3,
          1.25,
          "Data & Workload",
          "Parquet tables + ANALYZE TABLE\n8-10 SQL query templates\n(light filters to heavy joins)",
          "#f8fafc",
          "#3b82f6",
      ),
      (
          0.4,
          0.75,
          3.3,
          1.35,
          "Plan Cost Model",
          "Extract Spark plan features\n(joins, shuffles, scans, rows)\nPredict runtime + Heavy/Light tag",
          "#f8fafc",
          "#3b82f6",
      ),
      (
          4.7,
          2.55,
          3.9,
          1.25,
          "Scheduler Policies",
          "select(waiting, running, free, now)\nFIFO | Cost-SJF + Aging |\nHRRN | Heavy Concurrency Limit",
          "#fffbeb",
          "#d97706",
      ),
      (
          4.7,
          0.75,
          3.9,
          1.35,
          "Concurrent Executor",
          "Spark local[*] (FAIR scheduler)\nThreaded query execution\nLogs arrival, start, finish times",
          "#fffbeb",
          "#d97706",
      ),
      (
          9.3,
          1.6,
          2.4,
          1.45,
          "Evaluation & Metrics",
          "Makespan, Mean & P95\nResponse, Wait, Slowdown,\nHeavy Overlap & Charts",
          "#f0fdf4",
          "#16a34a",
      ),
  ]

  for x, y, w, h, title, body, fc, ec in boxes:
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h - 0.24,
        title,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        x + w / 2,
        y + (h - 0.35) / 2,
        body,
        ha="center",
        va="center",
        fontsize=8,
        color="#374151",
        linespacing=1.3,
    )

  arrow_kw = dict(
      arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.6, color="#4b5563"
  )
  ax.annotate("", xy=(2.05, 2.15), xytext=(2.05, 2.50), arrowprops=arrow_kw)
  ax.annotate("", xy=(4.65, 3.10), xytext=(3.75, 1.55), arrowprops=arrow_kw)
  ax.annotate("", xy=(6.2, 2.15), xytext=(6.2, 2.50), arrowprops=arrow_kw)
  ax.annotate("", xy=(7.1, 2.50), xytext=(7.1, 2.15), arrowprops=arrow_kw)
  ax.annotate("", xy=(9.25, 2.32), xytext=(8.65, 1.45), arrowprops=arrow_kw)

  fig.tight_layout()
  fig.savefig(out_path, dpi=220)
  plt.close(fig)
  return out_path


def draw_schedule_gantt(df: pd.DataFrame, out_path: Path) -> Path | None:
  """Compare job execution timelines side-by-side for FIFO vs best cost policy."""
  jobs = compute_job_level_metrics(df)
  policies_present = list(dict.fromkeys(jobs["policy"].astype(str)))
  if "FIFO" not in policies_present or len(policies_present) < 2:
    return None

  target_policy = next(
      (
          p
          for p in ["CostHeavyLimit", "CostSJF", "HRRNHeavyLimit", "HRRN"]
          if p in policies_present
      ),
      [p for p in policies_present if p != "FIFO"][0],
  )

  first_wl = jobs["workload"].iloc[0]
  sub = jobs[jobs["workload"] == first_wl]
  first_rep = sub["repeat"].iloc[0]
  sub = sub[sub["repeat"] == first_rep]

  fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
  for ax, pol in zip(axes, ["FIFO", target_policy]):
    pol_df = sub[sub["policy"] == pol].copy()
    if "aging" in pol_df.columns and pol_df["aging"].notna().any():
      first_aging = pol_df["aging"].dropna().iloc[0]
      pol_df = pol_df[pol_df["aging"] == first_aging]

    pol_df = pol_df.sort_values(["arrival", "start"]).reset_index(drop=True)
    t0 = pol_df["arrival"].min()

    for idx, row in pol_df.iterrows():
      arr = row["arrival"] - t0
      st = row["start"] - t0
      dur = max(row["finish"] - row["start"], 0.02)
      wait_dur = max(st - arr, 0.0)
      is_h = bool(row["heavy_flag"])

      if wait_dur > 0:
        ax.barh(
            idx,
            wait_dur,
            left=arr,
            height=0.65,
            color="#d1d5db",
            edgecolor="#9ca3af",
            hatch="//",
        )
      ax.barh(
          idx,
          dur,
          left=st,
          height=0.65,
          color="#dc2626" if is_h else "#2563eb",
          edgecolor="#1f2937",
          linewidth=0.7,
      )

    ax.set_title(f"{pol} (Workload: {first_wl})", fontweight="bold")
    ax.set_xlabel("Time Since First Arrival (s)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

  axes[0].set_ylabel("Query Index (Sorted by Arrival)")
  legend_handles = [
      mpatches.Patch(
          facecolor="#d1d5db",
          edgecolor="#9ca3af",
          hatch="//",
          label="Queue Wait Time",
      ),
      mpatches.Patch(
          facecolor="#2563eb", edgecolor="#1f2937", label="Light Query Execution"
      ),
      mpatches.Patch(
          facecolor="#dc2626", edgecolor="#1f2937", label="Heavy Query Execution"
      ),
  ]
  fig.suptitle(
      f"Execution Timeline Comparison: FIFO vs. {target_policy}",
      fontsize=12.5,
      fontweight="bold",
      y=0.97,
  )
  fig.legend(
      handles=legend_handles,
      loc="upper center",
      bbox_to_anchor=(0.5, 0.915),
      ncol=3,
      frameon=False,
  )
  fig.tight_layout(rect=[0, 0, 1, 0.86])
  fig.savefig(out_path, dpi=220)
  plt.close(fig)
  return out_path


def generate_dashboard_chart(summary: pd.DataFrame, out_path: Path) -> Path:
  """Generate a single 2x3 multi-metric comparison dashboard figure."""
  labels = make_policy_labels(summary)
  x = np.arange(len(labels))
  palette = ["#64748b" if "FIFO" in lbl else "#2563eb" for lbl in labels]

  panels = [
      ("makespan_mean", "makespan_std", "Makespan (s)"),
      ("mean_response_mean", "mean_response_std", "Mean Response Time (s)"),
      ("p95_response_mean", "p95_response_std", "P95 Response Time (s)"),
      ("mean_wait_mean", "mean_wait_std", "Mean Wait Time (s)"),
      ("heavy_mean_slowdown_mean", "heavy_mean_slowdown_std", "Heavy Query Slowdown"),
      ("heavy_overlap_ratio_mean", "heavy_overlap_ratio_std", "Heavy Overlap Ratio"),
  ]

  fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
  for ax, (mean_col, std_col, title) in zip(axes.flat, panels):
    y = summary[mean_col].fillna(0).to_numpy(dtype=float)
    yerr = (
        summary[std_col].fillna(0).to_numpy(dtype=float)
        if std_col in summary.columns
        else np.zeros_like(y)
    )
    bars = ax.bar(
        x,
        y,
        yerr=yerr,
        capsize=3,
        color=palette,
        edgecolor="#1e293b",
        linewidth=0.7,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, y):
      ax.text(
          bar.get_x() + bar.get_width() / 2,
          bar.get_height(),
          f"{val:.2f}",
          ha="center",
          va="bottom",
          fontsize=7.5,
      )

  fig.suptitle(
      "Scheduling Policy Performance Comparison (Gray = FIFO Baseline)",
      fontsize=13,
      fontweight="bold",
  )
  fig.tight_layout(rect=[0, 0, 1, 0.95])
  fig.savefig(out_path, dpi=220)
  plt.close(fig)
  return out_path


def generate_charts(
    summary: pd.DataFrame, df: pd.DataFrame, charts_dir: Path
) -> list[Path]:
  """Generate individual metric charts, 2x3 dashboard, architecture diagram, and Gantt timeline."""
  charts_dir.mkdir(parents=True, exist_ok=True)
  labels = make_policy_labels(summary)
  x = np.arange(len(labels))
  colors = ["#64748b" if "FIFO" in lbl else "#2563eb" for lbl in labels]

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
    bars = ax.bar(
        x,
        y,
        yerr=yerr,
        capsize=4,
        color=colors,
        edgecolor="#1e293b",
        linewidth=0.7,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by Policy")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, y):
      ax.text(
          bar.get_x() + bar.get_width() / 2,
          bar.get_height(),
          f"{val:.2f}",
          ha="center",
          va="bottom",
          fontsize=8,
      )
    fig.tight_layout()

    out_file = charts_dir / filename
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    saved.append(out_file)

  saved.append(generate_dashboard_chart(summary, charts_dir / "eval_dashboard.png"))
  saved.append(draw_architecture_diagram(charts_dir / "eval_system_architecture.png"))
  gantt = draw_schedule_gantt(df, charts_dir / "eval_gantt_comparison.png")
  if gantt is not None:
    saved.append(gantt)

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
  generate_charts(summary, df, charts_dir)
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