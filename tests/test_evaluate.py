from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    compute_heavy_overlap_ratio,
    compute_per_run_metrics,
    evaluate,
    summarize_by_policy,
)


def test_basic_metrics_and_slowdown():
  df = pd.DataFrame({
      "policy": ["FIFO", "FIFO"],
      "workload": ["w1", "w1"],
      "repeat": [0, 0],
      "job_id": ["j1", "j2"],
      "arrival": [0.0, 1.0],
      "start": [0.0, 3.0],
      "finish": [2.0, 5.0],
      "heavy": [False, True],
  })

  per_run = compute_per_run_metrics(df)
  assert len(per_run) == 1
  row = per_run.iloc[0]

  # makespan = 5.0 - 0.0 = 5.0
  assert row["makespan"] == pytest.approx(5.0)
  # waits: j1 -> 0.0, j2 -> 2.0 => mean = 1.0
  assert row["mean_wait"] == pytest.approx(1.0)
  # responses: j1 -> 2.0, j2 -> 4.0 => mean = 3.0
  assert row["mean_response"] == pytest.approx(3.0)
  # slowdowns: j1 -> 2.0/2.0 = 1.0, j2 -> 4.0/2.0 = 2.0 => mean = 1.5, heavy = 2.0
  assert row["mean_slowdown"] == pytest.approx(1.5)
  assert row["heavy_mean_slowdown"] == pytest.approx(2.0)
  assert row["heavy_overlap_ratio"] == pytest.approx(0.0)


def test_heavy_overlap_partial():
  # Heavy job A runs [0, 4], Heavy job B runs [2, 6].
  # Total heavy-active span is [0, 6] (duration 6.0); overlap is [2, 4] (duration 2.0).
  starts = np.array([0.0, 2.0])
  finishes = np.array([4.0, 6.0])
  heavy = np.array([True, True])

  ratio = compute_heavy_overlap_ratio(starts, finishes, heavy)
  assert ratio == pytest.approx(2.0 / 6.0)


def test_zero_service_time_does_not_crash():
  df = pd.DataFrame({
      "policy": ["SJF"],
      "workload": ["w1"],
      "repeat": [0],
      "job_id": ["j1"],
      "arrival": [1.0],
      "start": [2.0],
      "finish": [2.0],  # service time = 0.0
      "heavy": [0],
  })

  per_run = compute_per_run_metrics(df)
  assert np.isnan(per_run.iloc[0]["mean_slowdown"])
  assert np.isnan(per_run.iloc[0]["heavy_mean_slowdown"])


def test_end_to_end_cli_outputs(tmp_path: Path):
  csv_file = tmp_path / "results.csv"
  pd.DataFrame({
      "policy": ["FIFO", "SJF"],
      "workload": ["w1", "w1"],
      "repeat": [0, 0],
      "job_id": ["j1", "j2"],
      "arrival": [0.0, 0.0],
      "start": [0.0, 1.0],
      "finish": [4.0, 2.0],
      "heavy": [True, False],
  }).to_csv(csv_file, index=False)

  metrics_dir = tmp_path / "metrics"
  charts_dir = tmp_path / "charts"
  summary = evaluate(
      input_path=csv_file, metrics_dir=metrics_dir, charts_dir=charts_dir
  )

  assert not summary.empty
  assert (metrics_dir / "per_run_evaluation.csv").exists()
  assert (metrics_dir / "evaluation_by_policy.csv").exists()
  assert (charts_dir / "eval_makespan.png").exists()
  assert (charts_dir / "eval_mean_response.png").exists()
