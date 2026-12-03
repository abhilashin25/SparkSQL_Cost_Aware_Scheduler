from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from time import monotonic, sleep
from typing import Callable, Iterable


def execute_workload(
    jobs: Iterable[dict],
    query_runner: Callable[[dict], object],
    policy,
    capacity: int = 2,
    policy_name: str = "unknown",
    workload_name: str = "default",
    repeat: int = 1,
) -> list[dict]:
    """Execute jobs according to policy and return one timing record per job.

    Each job must contain: job_id, query_name, arrival_time, heavy.
    arrival_time is seconds relative to the start of this run.
    query_runner(job) performs the query; exceptions are recorded in the output.
    """
    if capacity < 1:
        raise ValueError("capacity must be at least 1")

    pending = sorted(list(jobs), key=lambda job: job["arrival_time"])
    waiting = []
    records = []
    start_clock = monotonic()
    running = {}

    def elapsed():
        return monotonic() - start_clock

    def run_one(job):
        query_runner(job)

    with ThreadPoolExecutor(max_workers=capacity) as pool:
        while pending or waiting or running:
            now = elapsed()

            while pending and pending[0]["arrival_time"] <= now:
                waiting.append(pending.pop(0))

            free = capacity - len(running)
            if free > 0 and waiting:
                running_jobs = [job for job, _ in running.values()]
                chosen_ids = policy.select(waiting, running_jobs, free, now)

                for job_id in chosen_ids:
                    job = next(
                        (job for job in waiting if job["job_id"] == job_id),
                        None,
                    )
                    if job is None:
                        raise ValueError(
                            f"Policy selected job {job_id!r}, "
                            "but it is not in the waiting queue"
                        )

                    waiting.remove(job)
                    job_start = elapsed()
                    future = pool.submit(run_one, job)
                    running[future] = (job, job_start)

            if running:
                timeout = None
                if pending:
                    timeout = max(0.0, pending[0]["arrival_time"] - elapsed())

                completed, _ = wait(
                    running,
                    timeout=timeout,
                    return_when=FIRST_COMPLETED,
                )

                for future in completed:
                    job, job_start = running.pop(future)
                    error = None

                    try:
                        future.result()
                    except Exception as exc:
                        error = repr(exc)

                    records.append({
                        "policy": policy_name,
                        "workload": workload_name,
                        "repeat": repeat,
                        "job_id": job["job_id"],
                        "query_name": job["query_name"],
                        "arrival": job["arrival_time"],
                        "start": job_start,
                        "finish": elapsed(),
                        "heavy": job.get("heavy"),
                        "error": error,
                    })

            elif pending:
                sleep(max(0.0, pending[0]["arrival_time"] - elapsed()))

            elif waiting:
                raise RuntimeError(
                    "Policy selected no jobs, but jobs remain waiting"
                )

    records.sort(key=lambda row: row["start"])
    return records