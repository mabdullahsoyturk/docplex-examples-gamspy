"""Resource-constrained project scheduling (cp/visu/rcpsp.py).

The cumulative functions become a time-indexed model with one binary per task and start time inside the window
given by the precedence graph and the horizon.
"""

from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "rcpsp_default.data"
HORIZON = 80


def windows(durations, successors, horizon):
    """Earliest and latest start times from the precedences (tasks are numbered topologically)."""
    n = len(durations)
    earliest, latest = [0] * n, [horizon - d for d in durations]
    for i in range(n):
        for j in successors[i]:
            earliest[j] = max(earliest[j], earliest[i] + durations[i])
    for i in reversed(range(n)):
        for j in successors[i]:
            latest[i] = min(latest[i], latest[j] - durations[i])
    return earliest, latest


def solve():
    lines = [list(map(int, line.split())) for line in DATA.read_text().splitlines() if line.split()]
    n_tasks, n_resources = lines[0]
    capacities, rows = lines[1], lines[2 : 2 + n_tasks]
    durations = [row[0] for row in rows]
    successors = [[q - 1 for q in row[2 + n_resources :]] for row in rows]
    earliest, latest = windows(durations, successors, HORIZON)

    m = gp.Container()
    p = gp.Set(m, "p", records=range(HORIZON + 1), description="time")
    q = gp.Alias(m, "q", alias_with=p)
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(1, n_tasks + 1)], description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    r = gp.Set(m, "r", records=[f"r{k}" for k in range(1, n_resources + 1)], description="resources")
    before = gp.Set(
        m, "before", domain=[t, t2], records=[(f"t{i + 1}", f"t{j + 1}") for i, js in enumerate(successors) for j in js]
    )
    window = gp.Set(
        m,
        "window",
        domain=[t, p],
        records=[(f"t{i + 1}", s) for i in range(n_tasks) for s in range(earliest[i], latest[i] + 1)],
        description="possible start times",
    )
    duration = gp.Parameter(m, "duration", domain=t, records=[(f"t{i + 1}", d) for i, d in enumerate(durations)])
    capacity = gp.Parameter(m, "capacity", domain=r, records=[(f"r{k + 1}", c) for k, c in enumerate(capacities)])
    demand = gp.Parameter(
        m,
        "demand",
        domain=[t, r],
        records=[(f"t{i + 1}", f"r{k + 1}", row[1 + k]) for i, row in enumerate(rows) for k in range(n_resources)],
    )

    start = gp.Variable(m, "start", type="binary", domain=[t, p], description="task t starts at time p")
    makespan = gp.Variable(m, "makespan", type="positive")
    once = gp.Equation(m, "once", domain=t)
    once[t] = gp.Sum(window[t, p], start[t, p]) == 1
    precedence = gp.Equation(m, "precedence", domain=[t, t2, p], description="t2 started by p: t finished by p")
    precedence[before[t, t2], p] = gp.Sum(q.where[window[t2, q] & (q.val <= p.val)], start[t2, q]) <= gp.Sum(
        q.where[window[t, q] & (q.val <= p.val - duration[t])], start[t, q]
    )
    resource = gp.Equation(m, "resource", domain=[r, p])
    resource[r, p] = (
        gp.Sum(
            gp.Domain(t, q).where[window[t, q] & (q.val <= p.val) & (q.val > p.val - duration[t])],
            demand[t, r] * start[t, q],
        )
        <= capacity[r]
    )
    finish = gp.Equation(m, "finish", domain=t)
    finish[t] = makespan >= gp.Sum(window[t, p], (p.val + duration[t]) * start[t, p])

    model = gp.Model(m, "rcpsp", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
