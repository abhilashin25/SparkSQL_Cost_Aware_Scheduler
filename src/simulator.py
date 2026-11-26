def simulate(policy, jobs, runtimes, capacity=2):
    """jobs: list of job records. runtimes: {job_id: seconds}.
    Returns (rows, metrics).
    """
    pending = sorted(jobs, key=lambda j: j["arrival_time"])
    waiting = []
    running = []
    rows = []
    now = 0.0

    while pending or waiting or running:
        #step 1 : finished jobs
        for job, start, finish in list(running):
            if finish <= now:
                running.remove((job,start,finish))
                rows.append({"job_id": job["job_id"], "arrival": job["arrival_time"], "start": start, "finish": finish, "heavy": job["heavy"]})
        #step 2: arrived jobs
        while pending and pending[0]["arrival_time"] <= now:
            waiting.append(pending.pop(0))

        #step 3: ask the policy
        free = capacity - len(running)
        if free > 0 and waiting:
            running_jobs = [job for job, _, _ in running]
            chosen = policy.select(waiting, running_jobs, free, now)
            for job_id in chosen:
                job = next(j for j in waiting if j["job_id"] == job_id)
                waiting.remove(job)
                running.append((job, now, now + runtimes[job_id]))

        #step 4 : jump to the next event
        next_times = [f for _, _, f in running]
        if pending:
            #pending[n] : n-1th job
            next_times.append(pending[0]["arrival_time"])
        if not next_times:
            if waiting:
                raise RuntimeError("Jobs are waiting but nothing can ever start")
            break
        now = min(next_times)

    #Metrics 
    response = [r["finish"] - r["arrival"] for r in rows]
    waits = [r["start"] - r["arrival"] for r in rows]
    metrics = {
        "mean_response" : sum(response) / len(response),
        "makespan" : max(r["finish"] for r in rows) - min(r["arrival"] for r in rows),
        "max_wait" : max(waits),
    }
    return rows, metrics
