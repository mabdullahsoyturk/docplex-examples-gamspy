"""Permutation flow shop: 20 jobs in the same order on 5 machines (cp/visu/flow_shop_permutation.py).

Sequence variables with same_sequence become an assignment of jobs to positions.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "flowshop_default.data"


def solve():
    values = np.array(DATA.read_text().split(), dtype=int)
    n_jobs, n_machines = values[:2]
    m = gp.Container()
    n = gp.Set(m, "n", records=[f"n{q}" for q in range(1, n_jobs + 1)], description="positions")
    j = gp.Set(m, "j", records=[f"j{q}" for q in range(1, n_jobs + 1)], description="jobs")
    k = gp.Set(m, "k", records=[f"m{q}" for q in range(1, n_machines + 1)], description="machines")
    k2 = gp.Alias(m, "k2", alias_with=k)
    duration = gp.Parameter(m, "duration", domain=[j, k], records=values[2:].reshape(n_jobs, n_machines))

    x = gp.Variable(m, "x", type="binary", domain=[j, n], description="job j is at position n")
    end = gp.Variable(m, "end", type="positive", domain=[n, k], description="end of position n on machine k")
    makespan = gp.Variable(m, "makespan", type="positive")
    one_position = gp.Equation(m, "one_position", domain=j)
    one_position[j] = gp.Sum(n, x[j, n]) == 1
    one_job = gp.Equation(m, "one_job", domain=n)
    one_job[n] = gp.Sum(j, x[j, n]) == 1
    work = gp.Sum(j, duration[j, k] * x[j, n])
    after_position = gp.Equation(m, "after_position", domain=[n, k])
    after_position[n, k] = end[n, k] >= end[n.lag(1), k] + work
    after_machine = gp.Equation(m, "after_machine", domain=[n, k])
    after_machine[n, k] = end[n, k] >= end[n, k.lag(1)] + work
    finish = gp.Equation(m, "finish", domain=[n, k], description="implied: remaining work after position n")
    n2 = gp.Alias(m, "n2", alias_with=n)
    finish[n, k] = makespan >= end[n, k] + gp.Sum(
        gp.Domain(j, n2).where[gp.Ord(n2) > gp.Ord(n)], duration[j, k] * x[j, n2]
    ) + gp.Sum(k2.where[gp.Ord(k2) > gp.Ord(k)], gp.Sum(j, duration[j, k2] * x[j, f"n{n_jobs}"]))

    model = gp.Model(m, "flow_shop", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
