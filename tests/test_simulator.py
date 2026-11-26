import pytest
from test_policies import make_job
from simulator import simulate
from policies import FIFO, CostSJF, CostHeavyLimit, HRRN, HRRNHeavyLimit

def six_jobs():
    jobs = [
        make_job("Q1", 3.0, True, 0.0),
        make_job("Q2", 2.5, True, 0.2),
        make_job("Q3", 0.3, False, 0.4),
        make_job("Q4", 0.5, False, 0.6),
        make_job("Q5", 0.4, False, 1.0),
        make_job("Q6", 0.6, False, 1.2),
    ]
    runtimes = {j["job_id"]: j["est_cost"] for j in jobs}
    return jobs, runtimes

def test_S1_cost_heavy_limit_example():
    #1. prepare
    jobs, runtimes = six_jobs()
    policy = CostHeavyLimit(aging=0.5, heavy_limit=1)
    #2. run
    rows, metrics = simulate(policy, jobs, runtimes, capacity=2)

    heavy = [r for r in rows if r["heavy"]]
    q1, q2 = sorted(heavy, key=lambda r: r["start"])
    assert q2["start"] >=q1["finish"] # Q2 starts only after Q1 finishes
    #3. check
    assert len(rows) == 6 #every job finished
    assert metrics["mean_response"] == pytest.approx(1.8) # accepts tiny rounding differences(with plain ==, a result like 1.79999... would fail)
    assert metrics["makespan"] == pytest.approx(5.5)


def test_S2_fifo_example():
    #1. prepare
    jobs, runtimes = six_jobs()
    policy = FIFO()
    #2. run
    rows, metrics = simulate(policy, jobs, runtimes, capacity=2)
    #3. check
    assert len(rows) == 6 #every job finished
    assert metrics["mean_response"] == pytest.approx(2.7) # accepts tiny rounding differences(with plain ==, a result like 1.79999... would fail)
    assert metrics["makespan"] == pytest.approx(4.0)
