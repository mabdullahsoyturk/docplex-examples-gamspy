"""Flow shop where every machine may have its own job order (cp/visu/flow_shop.py).

no_overlap becomes order binaries with big-M constraints. The first 7 of the 20 jobs are used, so that the MIP
proves optimality. models/cp/visu/flow_shop_permutation.py has the variant with one common order.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "flowshop_default.data"
JOBS = 7


def solve():
    values = np.array(DATA.read_text().split(), dtype=int)
    n_jobs, n_machines = values[:2]
    durations = values[2:].reshape(n_jobs, n_machines)[:JOBS]

    m = gp.Container()
    j = gp.Set(m, "j", records=[f"j{q}" for q in range(JOBS)], description="jobs")
    j2 = gp.Alias(m, "j2", alias_with=j)
    j3 = gp.Alias(m, "j3", alias_with=j)
    k = gp.Set(m, "k", records=[f"m{q}" for q in range(n_machines)], description="machines")
    k2 = gp.Alias(m, "k2", alias_with=k)
    duration = gp.Parameter(m, "duration", domain=[j, k], records=durations)
    head = gp.Parameter(m, "head", domain=[j, k], description="time needed before machine k")
    tail = gp.Parameter(m, "tail", domain=[j, k], description="time needed after machine k")
    head[j, k] = gp.Sum(k2.where[gp.Ord(k2) < gp.Ord(k)], duration[j, k2])
    tail[j, k] = gp.Sum(k2.where[gp.Ord(k2) > gp.Ord(k)], duration[j, k2])
    # length of the schedule with the jobs in the given order: an upper bound for the makespan
    end = np.zeros(n_machines, dtype=int)
    for row in durations:
        for q in range(n_machines):
            end[q] = max(end[q], end[q - 1] if q else 0) + row[q]
    horizon = int(end[-1])

    start = gp.Variable(m, "start", type="positive", domain=[j, k])
    first = gp.Variable(m, "first", type="binary", domain=[k, j, j2], description="j before j2 on machine k")
    makespan = gp.Variable(m, "makespan", type="positive")
    start.lo[j, k] = head[j, k]
    start.up[j, k] = horizon - tail[j, k] - duration[j, k]
    makespan.up[...] = horizon

    different = gp.Ord(j) != gp.Ord(j2)
    machines = gp.Equation(m, "machines", domain=[j, k])
    machines[j, k].where[gp.Ord(k) > 1] = start[j, k] >= start[j, k.lag(1)] + duration[j, k.lag(1)]
    order = gp.Equation(m, "order", domain=[k, j, j2])
    order[k, j, j2].where[gp.Ord(j) < gp.Ord(j2)] = first[k, j, j2] + first[k, j2, j] == 1
    no_cycle = gp.Equation(m, "no_cycle", domain=[k, j, j2, j3], description="implied: the order is transitive")
    distinct = different & (gp.Ord(j2) != gp.Ord(j3)) & (gp.Ord(j) != gp.Ord(j3))
    no_cycle[k, j, j2, j3].where[distinct] = first[k, j, j2] + first[k, j2, j3] + first[k, j3, j] <= 2
    no_overlap = gp.Equation(m, "no_overlap", domain=[k, j, j2])
    big_m = horizon - tail[j, k] - head[j2, k]
    no_overlap[k, j, j2].where[different] = start[j2, k] >= start[j, k] + duration[j, k] - big_m * (1 - first[k, j, j2])
    finish = gp.Equation(m, "finish", domain=[j, k], description="end, successors on the machine and the tail")
    finish[j, k] = makespan >= start[j, k] + duration[j, k] + tail[j, k]
    load = gp.Equation(m, "load", domain=[j, k], description="implied: work of the jobs after j on machine k")
    load[j, k] = makespan >= start[j, k] + duration[j, k] + gp.Sum(
        j2.where[different], duration[j2, k] * first[k, j, j2]
    )

    model = gp.Model(m, "flow_shop", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
