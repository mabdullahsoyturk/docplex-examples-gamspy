"""Open shop: operations of a job in any order (cp/visu/open_shop.py).

The two no_overlap constraints per operation become order binaries with big-M constraints.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "openshop_default.data"


def solve():
    values = np.array(DATA.read_text().split(), dtype=int)
    n_jobs, n_machines = values[:2]
    durations = values[2:].reshape(n_jobs, n_machines)

    m = gp.Container()
    j = gp.Set(m, "j", records=[f"j{q}" for q in range(n_jobs)], description="jobs")
    j2 = gp.Alias(m, "j2", alias_with=j)
    k = gp.Set(m, "k", records=[f"m{q}" for q in range(n_machines)], description="machines")
    k2 = gp.Alias(m, "k2", alias_with=k)
    duration = gp.Parameter(m, "duration", domain=[j, k], records=durations)
    longest = max(durations.sum(axis=0).max(), durations.sum(axis=1).max())
    big_m = 2 * int(longest)  # a schedule without unnecessary idle time is at most twice as long as the lower bound

    start = gp.Variable(m, "start", type="positive", domain=[j, k])
    machine_order = gp.Variable(m, "machine_order", type="binary", domain=[k, j, j2], description="j before j2 on k")
    job_order = gp.Variable(m, "job_order", type="binary", domain=[j, k, k2], description="job j on k before k2")
    makespan = gp.Variable(m, "makespan", type="positive")
    makespan.lo[...] = longest

    pair_j = gp.Ord(j) < gp.Ord(j2)
    pair_k = gp.Ord(k) < gp.Ord(k2)
    machine_1 = gp.Equation(m, "machine_1", domain=[k, j, j2])
    machine_1[k, j, j2].where[pair_j] = start[j2, k] >= start[j, k] + duration[j, k] - big_m * (
        1 - machine_order[k, j, j2]
    )
    machine_2 = gp.Equation(m, "machine_2", domain=[k, j, j2])
    machine_2[k, j, j2].where[pair_j] = start[j, k] >= start[j2, k] + duration[j2, k] - big_m * machine_order[k, j, j2]
    job_1 = gp.Equation(m, "job_1", domain=[j, k, k2])
    job_1[j, k, k2].where[pair_k] = start[j, k2] >= start[j, k] + duration[j, k] - big_m * (1 - job_order[j, k, k2])
    job_2 = gp.Equation(m, "job_2", domain=[j, k, k2])
    job_2[j, k, k2].where[pair_k] = start[j, k] >= start[j, k2] + duration[j, k2] - big_m * job_order[j, k, k2]
    finish = gp.Equation(m, "finish", domain=[j, k])
    finish[j, k] = makespan >= start[j, k] + duration[j, k]

    model = gp.Model(m, "open_shop", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
