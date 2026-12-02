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
  out["wait"] = np.maximum(out["start"] - out["arrival"], 0.0)
  out["service"] = np.maximum(out["finish"] - out["start"], 0.0)
  out["response"] = np.maximum(out["finish"] - out["arrival"], 0.0)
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
    services = grp["service"].to_numpy(dtype=float)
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
        "mean_service": float(np.mean(services)),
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
      "mean_service",
      "mean_slowdown",
      "heavy_mean_slowdown",
      "heavy_overlap_ratio",
  ]
  agg_spec = {col: ["mean", "std"] for col in metrics if col in per_run.columns}
  summary = per_run.groupby(group_cols, dropna=False, as_index=False).agg(
      agg_spec
  )
  summary.columns = [
      f"{col}_{stat}" if stat else col for col, stat in summary.columns
  ]
  return summary.round(4)


def make_policy_label(row) -> str:
  if hasattr(row, "aging") and pd.notna(row.aging):
    return f"{row.policy} (a={row.aging:g})"
  return str(row.policy)


def make_policy_labels(summary: pd.DataFrame) -> list[str]:
  return [make_policy_label(row) for row in summary.itertuples()]


def draw_response_boxplot(jobs: pd.DataFrame, out_path: Path) -> Path:
  """Boxplot of job-level response times across policies/aging configurations."""
  has_aging = "aging" in jobs.columns and jobs["aging"].notna().any()
  group_cols = ["policy", "aging"] if has_aging else ["policy"]

  labels: list[str] = []
  data_groups: list[np.ndarray] = []
  for keys, grp in jobs.groupby(group_cols, dropna=False, sort=False):
    if not isinstance(keys, tuple):
      keys = (keys,)
    if has_aging and pd.notna(keys[1]):
      labels.append(f"{keys[0]} (a={float(keys[1]):g})")
    else:
      labels.append(str(keys[0]))
    data_groups.append(grp["response"].to_numpy(dtype=float))

  fig, ax = plt.subplots(figsize=(11.5, 5.2))
  bp = ax.boxplot(
      data_groups,
      patch_artist=True,
      showfliers=False,
      widths=0.55,
      medianprops=dict(color="#111827", linewidth=1.8),
      whiskerprops=dict(color="#374151", linewidth=1.2),
      capprops=dict(color="#374151", linewidth=1.2),
  )

  for box, lbl in zip(bp["boxes"], labels):
    box.set_facecolor("#94a3b8" if "FIFO" in lbl else "#93c5fd")
    box.set_edgecolor("#1e293b")
    box.set_linewidth(1.0)

  x_pos = np.arange(1, len(labels) + 1)
  ax.set_xticks(x_pos)
  ax.set_xticklabels(
      labels, rotation=32, ha="right", rotation_mode="anchor", fontsize=8.5
  )
  ax.set_ylabel("Job Response Time (s)")
  ax.set_title(
      "Job Response Time Distribution by Policy (Excludes Extreme Outliers)",
      fontweight="bold",
      pad=10,
  )
  ax.grid(axis="y", linestyle="--", alpha=0.4)
  fig.tight_layout()
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return out_path


def draw_response_composition(summary: pd.DataFrame, out_path: Path) -> Path:
  """Stacked horizontal chart breaking average response time into wait + service."""
  labels = make_policy_labels(summary)
  wait_vals = summary["mean_wait_mean"].fillna(0).to_numpy(dtype=float)
  svc_vals = (
      summary["mean_service_mean"].fillna(0).to_numpy(dtype=float)
      if "mean_service_mean" in summary.columns
      else np.maximum(
          summary["mean_response_mean"].fillna(0).to_numpy(dtype=float)
          - wait_vals,
          0.0,
      )
  )

  y = np.arange(len(labels))
  fig, ax = plt.subplots(figsize=(10.5, 5.4))
  ax.barh(
      y,
      wait_vals,
      height=0.58,
      color="#f59e0b",
      edgecolor="#1e293b",
      linewidth=0.7,
      label="Mean Wait Time (s)",
  )
  ax.barh(
      y,
      svc_vals,
      left=wait_vals,
      height=0.58,
      color="#2563eb",
      edgecolor="#1e293b",
      linewidth=0.7,
      label="Mean Service Time (s)",
  )

  totals = wait_vals + svc_vals
  max_tot = float(np.max(totals)) if len(totals) > 0 else 1.0
  ax.set_xlim(0, max(1.0, max_tot * 1.15))
  for idx, tot in enumerate(totals):
    ax.text(
        tot + max_tot * 0.012,
        idx,
        f"{tot:.2f}s",
        va="center",
        ha="left",
        fontsize=8,
        color="#111827",
    )

  ax.set_yticks(y)
  ax.set_yticklabels(labels, fontsize=8.5)
  ax.invert_yaxis()
  ax.set_xlabel("Average Time per Query (s)")
  ax.set_title(
      "Response Time Composition: Queuing Wait vs. Execution Service",
      fontweight="bold",
      pad=10,
  )
  ax.grid(axis="x", linestyle="--", alpha=0.4)
  ax.legend(loc="lower right", frameon=True, fontsize=8.5)
  fig.tight_layout()
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return out_path


def draw_workload_heatmap(per_run: pd.DataFrame, out_path: Path) -> Path | None:
  """Heatmap of mean response time across policies and workloads."""
  if "workload" not in per_run.columns or per_run["workload"].nunique() < 2:
    return None

  df_copy = per_run.copy()
  df_copy["policy_label"] = [make_policy_label(r) for r in df_copy.itertuples()]
  pivot = df_copy.pivot_table(
      index="policy_label",
      columns="workload",
      values="mean_response",
      aggfunc="mean",
  )
  if pivot.empty:
    return None

  vals = pivot.to_numpy(dtype=float)
  fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.45 * len(pivot.index) + 1.5)))
  im = ax.imshow(vals, cmap="YlGnBu", aspect="auto")

  ax.set_xticks(np.arange(len(pivot.columns)))
  ax.set_xticklabels(
      [str(c) for c in pivot.columns], rotation=25, ha="right", fontsize=8.5
  )
  ax.set_yticks(np.arange(len(pivot.index)))
  ax.set_yticklabels([str(i) for i in pivot.index], fontsize=8.5)

  median_val = float(np.nanmedian(vals))
  for r_idx in range(vals.shape[0]):
    for c_idx in range(vals.shape[1]):
      cell_val = vals[r_idx, c_idx]
      if np.isnan(cell_val):
        continue
      txt_color = "white" if cell_val > median_val else "#111827"
      ax.text(
          c_idx,
          r_idx,
          f"{cell_val:.2f}",
          ha="center",
          va="center",
          fontsize=8,
          fontweight="bold",
          color=txt_color,
      )

  cbar = fig.colorbar(im, ax=ax)
  cbar.set_label("Mean Response Time (s)", fontsize=8.5)
  ax.set_title(
      "Mean Response Time (s) by Policy and Workload",
      fontweight="bold",
      pad=10,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return out_path


def draw_aging_line_charts(summary: pd.DataFrame, out_path: Path) -> Path | None:
  """Line charts showing metric trajectories across aging values."""
  if "aging" not in summary.columns or summary["aging"].notna().sum() < 2:
    return None

  aging_df = summary[summary["aging"].notna()].copy()
  aging_df["aging_num"] = pd.to_numeric(aging_df["aging"], errors="coerce")
  aging_df = aging_df.dropna(subset=["aging_num"]).sort_values("aging_num")
  if aging_df.empty:
    return None

  policies = list(dict.fromkeys(aging_df["policy"].astype(str)))
  panels = [
      ("mean_response_mean", "Mean Response Time (s)"),
      ("p95_response_mean", "P95 Response Time (s)"),
      ("heavy_mean_slowdown_mean", "Heavy Query Slowdown"),
      ("heavy_overlap_ratio_mean", "Heavy Overlap Ratio"),
  ]

  fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.8))
  colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]
  markers = ["o", "s", "^", "D", "P"]

  for ax, (col, ylabel) in zip(axes.flat, panels):
    if col not in aging_df.columns:
      ax.axis("off")
      continue
    for idx, pol in enumerate(policies):
      sub = aging_df[aging_df["policy"] == pol].sort_values("aging_num")
      ax.plot(
          sub["aging_num"].to_numpy(dtype=float),
          sub[col].fillna(0).to_numpy(dtype=float),
          marker=markers[idx % len(markers)],
          linewidth=2.0,
          color=colors[idx % len(colors)],
          label=pol,
      )
    ax.set_xlabel("Aging Factor")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs. Aging", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True)

  fig.suptitle(
      "Aging Parameter Sensitivity Across Policies",
      fontsize=13,
      fontweight="bold",
      y=0.98,
  )
  fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.4, w_pad=2.2)
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return out_path


def draw_policy_lollipop(summary: pd.DataFrame, out_path: Path) -> Path:
  """Horizontal lollipop comparison of mean response time and heavy overlap."""
  labels = make_policy_labels(summary)
  resp = summary["mean_response_mean"].fillna(0).to_numpy(dtype=float)
  overlap = summary["heavy_overlap_ratio_mean"].fillna(0).to_numpy(dtype=float)
  y = np.arange(len(labels))

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)

  ax1.hlines(y=y, xmin=0, xmax=resp, color="#93c5fd", linewidth=2.5)
  ax1.scatter(
      resp,
      y,
      color=["#64748b" if "FIFO" in lbl else "#2563eb" for lbl in labels],
      s=70,
      edgecolors="#111827",
      zorder=3,
  )
  for idx, val in enumerate(resp):
    ax1.text(val + max(resp) * 0.02, idx, f"{val:.2f}s", va="center", fontsize=8)
  ax1.set_xlim(0, max(1.0, float(np.max(resp)) * 1.18))
  ax1.set_xlabel("Mean Response Time (s)")
  ax1.set_title("Mean Response Time (Lower = Better)", fontweight="bold")
  ax1.grid(axis="x", linestyle="--", alpha=0.4)

  ax2.hlines(y=y, xmin=0, xmax=overlap, color="#fca5a5", linewidth=2.5)
  ax2.scatter(
      overlap,
      y,
      color=["#64748b" if "FIFO" in lbl else "#dc2626" for lbl in labels],
      s=70,
      edgecolors="#111827",
      zorder=3,
  )
  for idx, val in enumerate(overlap):
    ax2.text(
        val + max(overlap + [0.1]) * 0.02, idx, f"{val:.2f}", va="center", fontsize=8
    )
  ax2.set_xlim(0, max(0.15, float(np.max(overlap)) * 1.2))
  ax2.set_xlabel("Heavy Overlap Ratio")
  ax2.set_title("Heavy Query Overlap (Lower = Better)", fontweight="bold")
  ax2.grid(axis="x", linestyle="--", alpha=0.4)

  ax1.set_yticks(y)
  ax1.set_yticklabels(labels, fontsize=8.5)
  ax1.invert_yaxis()

  fig.suptitle(
      "Policy Comparison Lollipop Summary",
      fontsize=13,
      fontweight="bold",
      y=0.98,
  )
  fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.0)
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return out_path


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
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return out_path


def draw_schedule_gantt(jobs: pd.DataFrame, out_path: Path) -> Path | None:
  """Compare job execution timelines side-by-side for FIFO vs best cost policy."""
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

  fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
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
      y=0.98,
  )
  fig.legend(
      handles=legend_handles,
      loc="upper center",
      bbox_to_anchor=(0.5, 0.92),
      ncol=3,
      frameon=False,
  )
  fig.tight_layout(rect=[0, 0, 1, 0.85])
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return out_path


def generate_charts(
    summary: pd.DataFrame, per_run: pd.DataFrame, jobs: pd.DataFrame, charts_dir: Path
) -> list[Path]:
  """Generate varied visualizations (boxplots, stacked bars, heatmap, lines, lollipop, Gantt, architecture)."""
  charts_dir.mkdir(parents=True, exist_ok=True)
  saved: list[Path] = [
      draw_response_boxplot(jobs, charts_dir / "eval_response_distribution.png"),
      draw_response_composition(summary, charts_dir / "eval_response_composition.png"),
      draw_policy_lollipop(summary, charts_dir / "eval_policy_lollipop.png"),
      draw_architecture_diagram(charts_dir / "eval_system_architecture.png"),
  ]

  heatmap = draw_workload_heatmap(per_run, charts_dir / "eval_workload_heatmap.png")
  if heatmap is not None:
    saved.append(heatmap)

  aging_chart = draw_aging_line_charts(summary, charts_dir / "eval_aging_trends.png")
  if aging_chart is not None:
    saved.append(aging_chart)

  gantt = draw_schedule_gantt(jobs, charts_dir / "eval_gantt_comparison.png")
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
  jobs = compute_job_level_metrics(df)
  per_run = compute_per_run_metrics(df)
  summary = summarize_by_policy(per_run)

  per_run.to_csv(metrics_dir / "per_run_evaluation.csv", index=False)
  summary.to_csv(metrics_dir / "evaluation_by_policy.csv", index=False)
  generate_charts(summary, per_run, jobs, charts_dir)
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