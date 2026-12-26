"""Project scheduling with several modes per task (cp/visu/rcpsp_multi_mode.py and rcpsp_multi_mode_json.py).

Alternative optional intervals become time-indexed binaries per task, mode and start time.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "rcpspmm_default.json"
HORIZON = 50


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
    data = json.loads(DATA.read_text())
    tasks = data["tasks"]
    successors = [task["successors"] for task in tasks]
    earliest, latest = windows([min(q["duration"] for q in task["modes"]) for task in tasks], successors, HORIZON)
    modes = [(f"t{i}", f"m{k}", mode) for i, task in enumerate(tasks) for k, mode in enumerate(task["modes"])]

    m = gp.Container()
    p = gp.Set(m, "p", records=range(HORIZON + 1), description="time")
    q = gp.Alias(m, "q", alias_with=p)
    t = gp.Set(m, "t", records=[f"t{i}" for i in range(len(tasks))], description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    k = gp.Set(m, "k", records=[f"m{n}" for n in range(max(len(task["modes"]) for task in tasks))], description="modes")
    r = gp.Set(m, "r", records=["r0", "r1"], description="renewable resources")
    s = gp.Set(m, "s", records=["s0", "s1"], description="non-renewable resources")
    before = gp.Set(
        m, "before", domain=[t, t2], records=[(f"t{i}", f"t{j}") for i, js in enumerate(successors) for j in js]
    )
    window = gp.Set(
        m,
        "window",
        domain=[t, k, p],
        records=[
            (a, b, v)
            for a, b, mode in modes
            for v in range(earliest[int(a[1:])], HORIZON - mode["duration"] + 1)
            if v <= latest[int(a[1:])]
        ],
        description="possible start times",
    )
    duration = gp.Parameter(m, "duration", domain=[t, k], records=[(a, b, mode["duration"]) for a, b, mode in modes])
    demand = gp.Parameter(
        m,
        "demand",
        domain=[t, k, r],
        records=[(a, b, f"r{n}", v) for a, b, mode in modes for n, v in enumerate(mode["demandRenewable"])],
    )
    use = gp.Parameter(
        m,
        "use",
        domain=[t, k, s],
        records=[(a, b, f"s{n}", v) for a, b, mode in modes for n, v in enumerate(mode["demandNonRenewable"])],
    )
    capacity = gp.Parameter(
        m, "capacity", domain=r, records=[(f"r{n}", v) for n, v in enumerate(data["capacityRenewable"])]
    )
    stock = gp.Parameter(
        m, "stock", domain=s, records=[(f"s{n}", v) for n, v in enumerate(data["capacityNonRenewable"])]
    )

    start = gp.Variable(m, "start", type="binary", domain=[t, k, p], description="task t starts at p in mode k")
    makespan = gp.Variable(m, "makespan", type="positive")
    once = gp.Equation(m, "once", domain=t)
    once[t] = gp.Sum(window[t, k, p], start[t, k, p]) == 1
    precedence = gp.Equation(m, "precedence", domain=[t, t2, p], description="t2 started by p: t finished by p")
    precedence[before[t, t2], p] = gp.Sum(
        gp.Domain(k, q).where[window[t2, k, q] & (q.val <= p.val)], start[t2, k, q]
    ) <= gp.Sum(gp.Domain(k, q).where[window[t, k, q] & (q.val <= p.val - duration[t, k])], start[t, k, q])
    renewable = gp.Equation(m, "renewable", domain=[r, p])
    running = window[t, k, q] & (q.val <= p.val) & (q.val > p.val - duration[t, k])
    renewable[r, p] = gp.Sum(gp.Domain(t, k, q).where[running], demand[t, k, r] * start[t, k, q]) <= capacity[r]
    non_renewable = gp.Equation(m, "non_renewable", domain=s)
    non_renewable[s] = gp.Sum(window[t, k, p], use[t, k, s] * start[t, k, p]) <= stock[s]
    finish = gp.Equation(m, "finish", domain=t)
    finish[t] = makespan >= gp.Sum(window[t, k, p], (p.val + duration[t, k]) * start[t, k, p])

    model = gp.Model(m, "rcpsp_mm", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
