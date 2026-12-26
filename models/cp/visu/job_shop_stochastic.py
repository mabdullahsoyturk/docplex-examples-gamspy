"""Job shop with one job order per machine for all scenarios (cp/visu/job_shop_stochastic.py).

same_sequence means that the order binaries do not depend on the scenario; the start times do. The expected makespan is
minimised.
cp/basic/sched_jobshop_blackbox.py solves a similar problem with a simulation as black box.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "stochastic_jobshop_default.data"
SCENARIOS = 20


def solve():
    values = np.array(DATA.read_text().split(), dtype=int)
    n_jobs, n_machines, n_scenarios = values[:3]
    size = n_jobs * n_machines
    machines = values[3 : 3 + size].reshape(n_jobs, n_machines)
    durations = values[3 + size :].reshape(n_scenarios, n_jobs, n_machines)[:SCENARIOS]

    m = gp.Container()
    w = gp.Set(m, "w", records=[f"w{q}" for q in range(SCENARIOS)], description="scenarios")
    j = gp.Set(m, "j", records=[f"j{q}" for q in range(n_jobs)], description="jobs")
    j2 = gp.Alias(m, "j2", alias_with=j)
    j3 = gp.Alias(m, "j3", alias_with=j)
    k = gp.Set(m, "k", records=[f"m{q}" for q in range(n_machines)], description="machines")
    k2 = gp.Alias(m, "k2", alias_with=k)
    next_on = gp.Set(
        m,
        "next_on",
        domain=[j, k, k2],
        records=[(f"j{a}", f"m{p}", f"m{q}") for a, row in enumerate(machines) for p, q in zip(row, row[1:])],
        description="job j goes from one machine to the next",
    )
    steps = [(a, s) for a in range(n_jobs) for s in range(n_machines)]
    duration = gp.Parameter(
        m,
        "duration",
        domain=[w, j, k],
        records=[
            (f"w{q}", f"j{a}", f"m{machines[a, s]}", durations[q, a, s]) for q in range(SCENARIOS) for a, s in steps
        ],
    )
    head = gp.Parameter(
        m,
        "head",
        domain=[w, j, k],
        records=[
            (f"w{q}", f"j{a}", f"m{machines[a, s]}", durations[q, a, :s].sum())
            for q in range(SCENARIOS)
            for a, s in steps
        ],
        description="work of the job before this machine",
    )
    tail = gp.Parameter(
        m,
        "tail",
        domain=[w, j, k],
        records=[
            (f"w{q}", f"j{a}", f"m{machines[a, s]}", durations[q, a, s + 1 :].sum())
            for q in range(SCENARIOS)
            for a, s in steps
        ],
        description="work of the job after this machine",
    )
    big_m = gp.Parameter(m, "big_m", domain=w, description="total work of the scenario")
    big_m[w] = gp.Sum((j, k), duration[w, j, k])

    start = gp.Variable(m, "start", type="positive", domain=[w, j, k])
    first = gp.Variable(m, "first", type="binary", domain=[k, j, j2], description="j before j2 on k in all scenarios")
    makespan = gp.Variable(m, "makespan", type="positive", domain=w)
    start.lo[w, j, k] = head[w, j, k]
    different = gp.Ord(j) != gp.Ord(j2)

    precedence = gp.Equation(m, "precedence", domain=[w, j, k, k2])
    precedence[w, next_on[j, k, k2]] = start[w, j, k2] >= start[w, j, k] + duration[w, j, k]
    order = gp.Equation(m, "order", domain=[k, j, j2])
    order[k, j, j2].where[gp.Ord(j) < gp.Ord(j2)] = first[k, j, j2] + first[k, j2, j] == 1
    no_cycle = gp.Equation(m, "no_cycle", domain=[k, j, j2, j3], description="implied: the order is transitive")
    distinct = different & (gp.Ord(j2) != gp.Ord(j3)) & (gp.Ord(j) != gp.Ord(j3))
    no_cycle[k, j, j2, j3].where[distinct] = first[k, j, j2] + first[k, j2, j3] + first[k, j3, j] <= 2
    no_overlap = gp.Equation(m, "no_overlap", domain=[w, k, j, j2])
    no_overlap[w, k, j, j2].where[different] = start[w, j2, k] >= start[w, j, k] + duration[w, j, k] - big_m[w] * (
        1 - first[k, j, j2]
    )
    finish = gp.Equation(m, "finish", domain=[w, j, k])
    finish[w, j, k] = makespan[w] >= start[w, j, k] + duration[w, j, k] + tail[w, j, k]
    load = gp.Equation(m, "load", domain=[w, j, k], description="implied: work after job j on machine k")
    load[w, j, k] = makespan[w] >= start[w, j, k] + duration[w, j, k] + gp.Sum(
        j2.where[different], duration[w, j2, k] * first[k, j, j2]
    )

    model = gp.Model(
        m,
        "stochastic",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(w, makespan[w]) / SCENARIOS,
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=1e-4, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
