1. policies.py
 - this file includes policies we have to compare when we want to show our scheduler's competency
  (1)FIFO
  (2)SJF
  (3)CostheavyLimit
  (4)HRRN(not finished yet)
  (5)HRRNHeavyLimit(not finished yet)

2. test/test_policies.py
 - this file includes test cases(9 test) 
 (1) test1 -> FIFO will pick earliest arrival(expected : ["Q1"])
    : FIFO ignores cost and only looks at arrival time
 (2) test2 -> CostSJF picks the cheapest one (expected : ["Q2"])
    : nobody has waited yet, so aging adds nothing and only cost matters
 (3) test3 -> aging lets an expensive job go first (expected: ["Q1"])
    : The lower value wins
 (4) test4 -> a heavy job is skipped (expected:["Q3"])
    : Q2 is cheaper, but starting it would make 2 heavy queries run at once. so It's skipped , and Q3 takes the slot
 (5) test 5 -> only 1 heavy job starts, even with 2 free slots (expected: ["Q1", "Q3"])
    : Q1 starts first. Q2 is then blocked, because Q1 is now running heavy. Q3 fills the second slot.
 (6) test 6 -> everything is blocked (expected : start nothing)
    : every waiting job would break the heavu limit, so the right decision is to wait, even though a slot is free
 (7) test 7 -> never more jobs than free slots 
    : for every policy, at most 2 IDs, all from the waiting list
    : catches starting too many queries, or returning IDs that don't exist or are already running
 (8) test 8 -> ties are broken consistently
    : with equal priority and arrival, the job ID decides which query should be executed
 (9) test 9 -> nothing waiting -> return nothing

3. How to run the tests : python -m pytest -v

4. Added HRRN, HRRNHeavyLimit to the import example

5. Add 2 lines to the policy list
  - HRRN() : priority = (waited + est_cost) / est_cost , and highest first; no aging setting
  - HRRNHeavyLimit(heavy_limit = 1) : HRRN + never two heavy queries at once

6. change the test count from 9 to 12
