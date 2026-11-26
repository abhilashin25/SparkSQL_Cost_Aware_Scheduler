class Policy:
    def __init__(self, heavy_limit=None):
        self.heavy_limit = heavy_limit
    #Each childe classes(FIFO, CostSJF, CostHeavyLimit) will implement this function
    def priority(self, job, now):
        raise NotImplementedError
    def select(self, waiting, running, free, now):
        if free <=0 or not waiting:
            return []
        heavy_running = sum(1 for j in running if j["heavy"])
        #sorting waiting jobs
        ranked = sorted(waiting, key=lambda j:(self.priority(j, now), j["arrival_time"], j["job_id"]))
        #go down the sorted list
        chosen = []
        for job in ranked:
            if len(chosen) == free:
                break  
            if (self.heavy_limit is not None and job["heavy"] and heavy_running >= self.heavy_limit):
                continue
            chosen.append(job["job_id"])
            if job["heavy"]:
                heavy_running+=1
        return chosen

#First arrive, first out
class FIFO(Policy):
    def priority(self, job, now):
        return job["arrival_time"]

class CostSJF(Policy):
    def __init__(self, aging=0.5, heavy_limit=None):
        super().__init__(heavy_limit)
        self.aging = aging
    def priority(self, job, now):
        waited = now - job["arrival_time"]
        #cheapest first with aging
        return job["est_cost"] - (self.aging * waited) 

#never two heavy queries at once
class CostHeavyLimit(CostSJF):
    def __init__(self, aging=0.5, heavy_limit=1):
        super().__init__(aging, heavy_limit)

#whenever the slots become free, the scheduler calculates a response ratio for every process waiting and selects the process with the highest ratio to run next
class HRRN(Policy):
    def priority(self, job, now):
        waited = now - job["arrival_time"]
        cost = max(job["est_cost"], 1e-9)
        ratio = (waited + cost) / job["est_cost"]
        #in HRRN, the highest ratio should go first, while select() started the lowest priority value first
        return -ratio

class HRRNHeavyLimit(HRRN):
    def __init__(self, heavy_limit=1):
        super().__init__(heavy_limit)

