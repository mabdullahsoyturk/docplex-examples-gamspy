"""Flexible job shop: every operation chooses a machine (cp/visu/job_shop_flexible.py).

Alternative optional intervals become assignment binaries, no_overlap big-M constraints. The first 8 of the 20 jobs
of the default instance are used. Upstream links the operations with end_before_start(op, previous op), so the jobs run
backwards; the shortest makespan is the same as for the usual order, which is used here.
"""

from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "jobshopflex_default.data"
JOBS = 8


def read_jobs():
    """For every job the list of operations, each a list of (machine, duration)."""
    lines = [list(map(int, line.split())) for line in DATA.read_text().splitlines() if line.split()]
    jobs = []
    for line in lines[1 : JOBS + 1]:
        numbers = iter(line)
        job = [[(next(numbers), next(numbers)) for _ in range(next(numbers))] for _ in range(next(numbers))]
        # the file lists a machine twice for some operations; only the shorter duration matters
        jobs.append([[(k, min(d for q, d in op if q == k)) for k in dict.fromkeys(q for q, _ in op)] for op in job])
    return jobs, lines[0][1]


def solve():
    jobs, n_machines = read_jobs()
    choices = [(f"j{j}_{o}", f"m{k}", d) for j, job in enumerate(jobs) for o, op in enumerate(job) for k, d in op]
    operations = [f"j{j}_{o}" for j, job in enumerate(jobs) for o in range(len(job))]
    shortest = [[min(d for _, d in op) for op in job] for job in jobs]
    heads = [(f"j{j}_{o}", sum(job[:o])) for j, job in enumerate(shortest) for o in range(len(job))]
    tails = [(f"j{j}_{o}", sum(job[o + 1 :])) for j, job in enumerate(shortest) for o in range(len(job))]
    # greedy schedule in the given order on the fastest machines, an upper bound for the makespan
    free, horizon = [0] * (n_machines + 1), 0
    ready = [0] * len(jobs)
    for o in range(max(map(len, jobs))):
        for j, job in enumerate(jobs):
            if o < len(job):
                ready[j], k = min((max(ready[j], free[k]) + d, k) for k, d in job[o])
                free[k] = ready[j]
                horizon = max(horizon, ready[j])

    m = gp.Container()
    i = gp.Set(m, "i", records=operations, description="operations")
    i2 = gp.Alias(m, "i2", alias_with=i)
    k = gp.Set(m, "k", records=[f"m{q}" for q in range(1, n_machines + 1)], description="machines")
    follows = gp.Set(
        m,
        "follows",
        domain=[i, i2],
        records=[(a, b) for a, b in zip(operations, operations[1:]) if a.split("_")[0] == b.split("_")[0]],
        description="consecutive operations of a job",
    )
    same_job = gp.Set(
        m,
        "same_job",
        domain=[i, i2],
        records=[(a, b) for a in operations for b in operations if a.split("_")[0] == b.split("_")[0]],
    )
    duration = gp.Parameter(m, "duration", domain=[i, k], records=choices)
    head = gp.Parameter(m, "head", domain=i, records=heads, description="shortest time before the operation")
    tail = gp.Parameter(m, "tail", domain=i, records=tails, description="shortest time after the operation")
    pair = gp.Set(m, "pair", domain=[i, i2], description="operations of different jobs that may share a machine")
    pair[i, i2] = (
        (gp.Ord(i) < gp.Ord(i2)) & ~same_job[i, i2] & (gp.Sum(k.where[duration[i, k] & duration[i2, k]], 1) > 0)
    )

    does = gp.Variable(m, "does", type="binary", domain=[i, k], description="operation i is done on machine k")
    first = gp.Variable(m, "first", type="binary", domain=[i, i2], description="i before i2 if on the same machine")
    start = gp.Variable(m, "start", type="positive", domain=i)
    makespan = gp.Variable(m, "makespan", type="positive")
    does.fx[i, k].where[duration[i, k] == 0] = 0
    start.lo[i] = head[i]
    makespan.up[...] = horizon

    length = gp.Sum(k, duration[i, k] * does[i, k])
    one_machine = gp.Equation(m, "one_machine", domain=i)
    one_machine[i] = gp.Sum(k, does[i, k]) == 1
    precedence = gp.Equation(m, "precedence", domain=[i, i2])
    precedence[follows[i, i2]] = start[i2] >= start[i] + length
    finish = gp.Equation(m, "finish", domain=i)
    finish[i] = makespan >= start[i] + length + tail[i]
    shared = duration[i, k] & duration[i2, k]
    not_both = 2 - does[i, k] - does[i2, k]
    before = gp.Equation(m, "before", domain=[i, i2, k])
    big_1 = horizon - tail[i] - head[i2]
    before[i, i2, k].where[pair[i, i2] & shared] = start[i2] >= start[i] + duration[i, k] - big_1 * (
        1 - first[i, i2] + not_both
    )
    after = gp.Equation(m, "after", domain=[i, i2, k])
    big_2 = horizon - tail[i2] - head[i]
    after[i, i2, k].where[pair[i, i2] & shared] = start[i] >= start[i2] + duration[i2, k] - big_2 * (
        first[i, i2] + not_both
    )

    model = gp.Model(m, "flexible", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
