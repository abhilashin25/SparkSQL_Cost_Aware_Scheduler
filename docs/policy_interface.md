DRAFT - proposal from Member 3
1. Function
    policy.select(waiting, running, free, now)

    -waiting: queries that arrived but haven't started
    -running: queries running right now
    -free: how many slots are open
    -now: the current time, in seconds since the workload started

2. Job record (fields from our team plan)
    job_id, query_name, sql, arrival_time, est_cost, heavy
    Example:
    {
        "job_id" : "Q7", "query_name" : "...", "sql" : "...",
        "arrival_time" : 3.2, "est_cost" : 0.45, "heavy" : False
    }

3. Return value
    [the list of IDs of the queries to start now]
    Rules:
    - [Only IDs from waiting]
    - [At most free IDs]
    - [Returning nothing is allowed, because sometimes the right choice is to wait]

4. Creating a policy
    example : CostHeavyLimit(aging=0.5, heavy_limit=1)

5. Policy names(use these exact names in the results CSV)
    - FIFO, CostSJF, CostHeavyLimit, HRRN, HRRNHeavyLimit

6. Example (policy: CostHeavyLimit(aging=0.5, heavy_limit=1))
    waiting = [
        {"job_id" : "Q2", "est_cost" : 2.7, "heavy" : True, "arrival_time" : 2.0,...}
        {"job_id" : "Q5", "est_cost" : 0.4, "heavy" : False, "arrival_time" : 9.0,...}
        {"job_id" : "Q6", "est_cost" : 0.6, "heavy" : False, "arrival_time" : 10.0,...}
    ]
    running = [
        {"job_id" : "Q1", "est_cost" : 9.0, "heavy" : True, "arrival_time" : 0.0,...}
    ]
    free =1
    now = 10.0

    Priority(cost - 0.5 x seconds waited):
    Q2 = 2.7 - 0.5 x 8 = -1.3
    Q5 = 0.4 - 0.5 x 1 = -0.1
    Q6 = 0.6 - 0.5 x 0 = 0.6
    Sorted: Q2, Q5, Q6

    -> select() returns ["Q5"] -> why: Q2 is first by priority, but it is heavy and Q1(heavy) is already running, so it is skipped(based on workflow); Q5 is next and light, so it starts

7. Questions for Member 4(Ashish)
    - Will you call select() every time a query arrives or finishes
    while at least one slot is free?

    **each query has three time normally: arrival_time -> (waiting) -> start_time -> (running) -> finish_time**