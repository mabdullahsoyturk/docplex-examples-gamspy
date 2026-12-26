"""Classical job shop, instance ft06 (cp/visu/job_shop_basic.py).

no_overlap becomes one order binary per pair of operations on a machine, with big-M constraints.
"""

from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "jobshop_ft06.data"


def solve():
    lines = [list(map(int, line.split())) for line in DATA.read_text().splitlines() if line.split()]
    n_jobs, n_machines = lines[0]
    route = [(j, s, lines[1 + j][2 * s], lines[1 + j][2 * s + 1]) for j in range(n_jobs) for s in range(n_machines)]

    m = gp.Container()
    j = gp.Set(m, "j", records=[f"j{q}" for q in range(n_jobs)], description="jobs")
    j2 = gp.Alias(m, "j2", alias_with=j)
    k = gp.Set(m, "k", records=[f"m{q}" for q in range(n_machines)], description="machines")
    next_on = gp.Set(
        m,
        "next_on",
        domain=[j, k, k],
        records=[(f"j{a[0]}", f"m{a[2]}", f"m{b[2]}") for a, b in zip(route, route[1:]) if a[0] == b[0]],
        description="job j goes from one machine to the next",
    )
    k2 = gp.Alias(m, "k2", alias_with=k)
    duration = gp.Parameter(m, "duration", domain=[j, k], records=[(f"j{a}", f"m{c}", d) for a, _, c, d in route])
    big_m = sum(d for *_, d in route)

    start = gp.Variable(m, "start", type="positive", domain=[j, k])
    first = gp.Variable(m, "first", type="binary", domain=[k, j, j2], description="j before j2 on machine k")
    makespan = gp.Variable(m, "makespan", type="positive")
    precedence = gp.Equation(m, "precedence", domain=[j, k, k2])
    precedence[next_on[j, k, k2]] = start[j, k2] >= start[j, k] + duration[j, k]
    order = gp.Equation(m, "order", domain=[k, j, j2])
    order[k, j, j2].where[gp.Ord(j) < gp.Ord(j2)] = first[k, j, j2] + first[k, j2, j] == 1
    no_overlap = gp.Equation(m, "no_overlap", domain=[k, j, j2])
    no_overlap[k, j, j2].where[gp.Ord(j) != gp.Ord(j2)] = start[j2, k] >= start[j, k] + duration[j, k] - big_m * (
        1 - first[k, j, j2]
    )
    finish = gp.Equation(m, "finish", domain=[j, k])
    finish[j, k] = makespan >= start[j, k] + duration[j, k]

    model = gp.Model(m, "job_shop", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
