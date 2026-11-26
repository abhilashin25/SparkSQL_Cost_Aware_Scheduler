from policies import FIFO, CostSJF, CostHeavyLimit, HRRN, HRRNHeavyLimit

def make_job(job_id, est_cost, heavy, arrival_time):
    return {
        "job_id": job_id,
        "query_name" : "fake",
        "sql" : "SELECT 1",
        "arrival_time": arrival_time,
        "est_cost": est_cost,
        "heavy" : heavy
    }

def all_policies():
    return [FIFO(), CostSJF(aging=0.5), CostHeavyLimit(aging=0.5, heavy_limit=1), HRRN(), HRRNHeavyLimit(heavy_limit=1)]

#The function name must start with "test_". That's how pytest finds it
def test_t1_fifo_picks_earliest_arrival():
    #1. prepare
    waiting = [
        make_job("Q1", 5.0, False, 0.0),
        make_job("Q2", 1.0, False, 1.0),
    ]
    policy = FIFO()
    #2.run
    result = policy.select(
        waiting, running=[], free=1, now=2.0
    )
    #3.check
    assert result == ["Q1"]

def test_t2_cheapest_first():
    #1. prepare
    waiting = [
        make_job("Q1", 5.0, False, 0.0),
        make_job("Q2", 1.0, False, 1.0),
    ]
    policy = CostSJF(aging = 0.5)
    #2.run
    result = policy.select(
        waiting, running=[], free=1, now=2.0
    )
    assert result == ["Q2"]

def test_t3_aging():
    #1. prepare
    waiting = [
        make_job("Q1", 9.0, False, 0.0),
        make_job("Q2", 0.3, False, 20),
    ]
    policy = CostSJF(aging = 0.5)
    #2.run
    result = policy.select(
        waiting, running=[], free=1, now=20
    )
    assert result == ["Q1"]

def test_t4_heavy_skipped():
    #1. prepare
    waiting = [
        make_job("Q2", 2.0, True, 0.0),
        make_job("Q3", 3.0, False, 0.0),
    ]
    policy = CostHeavyLimit(aging=0.5, heavy_limit=1)
    #2.run
    result = policy.select(
        waiting, running=[make_job("Q1",9.0,True,0.0)], free=1, now=0.0
    )
    assert result == ["Q3"]

def test_t5_only_1_heavy():
    #1. prepare
    waiting = [
        make_job("Q1", 1.0, True, 0.0),
        make_job("Q2", 2.0, True, 0.0),
        make_job("Q3", 5.0, False, 0.0),
    ]
    policy = CostHeavyLimit(aging=0.5, heavy_limit=1)
    #2.run
    result = policy.select(
        waiting, running=[], free=2, now=0.0
    )
    assert result == ["Q1","Q3"]

def test_t6_all_heavy_blocked():
    #1. prepare
    waiting = [
        make_job("Q2", 1.0, True, 0.0),
        make_job("Q3", 2.0, True, 0.0),
    ]
    policy = CostHeavyLimit(aging=0.5, heavy_limit=1)
    #2.run
    result = policy.select(
        waiting, running=[make_job("Q1",9.0,True,0.0)], free=1, now=0.0
    )
    assert result == []


def test_t7_never_more_than_free():
    #prepare: 5 light jobs, all arrived at time 0
    waiting = [
        make_job("Q1", 1.0, False, 0.0),
        make_job("Q2", 2.0, False, 0.0),
        make_job("Q3", 3.0, False, 0.0),
        make_job("Q4", 4.0, False, 0.0),
        make_job("Q5", 5.0, False, 0.0),
    ]
    waiting_ids = ["Q1", "Q2", "Q3","Q4", "Q5"]

    for policy in all_policies():
        #run
        result = policy.select(
            waiting, running=[], free=2, now=0.0
        )
        #check: never more than free
        assert len(result) <= 2, f"{type(policy).__name__} choose too many"
        for job in result:
            assert job in waiting_ids

def test_t8_tie():
    #1. prepare
    waiting = [
        make_job("Q2", 1.0, False, 0.0),
        make_job("Q1", 1.0, False, 0.0),
    ]
    policy = CostSJF(aging=0.5)
    #2.run
    result = policy.select(
        waiting, running=[], free=1, now=0.0
    )
    assert result == ["Q1"]

def test_t9_empty_waiting_returns_empty():
    for policy in all_policies():
        result = policy.select(
            waiting=[], running=[], free=1, now=0.0
        )
        assert result == []

def test_t10_cheaper_first():
    waiting = [
        make_job("Q1",5.0, False, 0),
        make_job("Q2",1.0,False,0)
    ]
    policy = HRRN()
    result = policy.select(
        waiting, running=[],free = 1, now = 10.0
    )
    assert result == ["Q2"]

def test_t11_long_wait_wins():
    waiting = [
        #Q1 waited 20sec while Q2 waited 1sec(20.0 - 19)
        make_job("Q1",5.0, False, 0),
        make_job("Q2",0.5,False,19)
    ]
    policy = HRRN()
    result = policy.select(
        waiting, running = [], free = 1, now = 20.0
    )
    assert result == ["Q1"]

def test_t12_heavy_skipped():
    waiting = [
        make_job("Q2",2.0, True, 0),
        make_job("Q3",3.0,False,0)
    ]
    policy = HRRNHeavyLimit(heavy_limit = 1)
    result = policy.select(
        waiting, running=[make_job("Q1",9.0, True, 0.0)], free=1, now = 0.0
    )
    assert result == ["Q3"]