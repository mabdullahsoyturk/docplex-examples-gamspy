"""Makespan of 50 tasks on two machines with sequence dependent setup times (cp/visu/setup_times.py).

Setup times depend on the task types and some changes are forbidden (-1). The model assigns tasks to machines and
counts per machine how often a type follows another one; balanced and connected counts form a sequence (Eulerian
path), and the machine is busy for the sum of its durations and setups. As upstream, both machines use
TASK_DUR_M1; the list TASK_DUR_M2 is defined there but never used.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "setup_times.json"


def solve():
    data = json.loads(DATA.read_text())
    setups = np.array([data["SETUP_M1"], data["SETUP_M2"]])
    n_types = setups.shape[1]
    types = data["TASK_TYPE"]
    n_tasks = len(types)

    m = gp.Container()
    k = gp.Set(m, "k", records=["M1", "M2"], description="machines")
    i = gp.Set(m, "i", records=[f"i{q}" for q in range(n_tasks)], description="tasks")
    a = gp.Set(m, "a", records=[f"type{q}" for q in range(n_types)], description="task types")
    b = gp.Alias(m, "b", alias_with=a)
    of_type = gp.Set(m, "of_type", domain=[i, a], records=[(f"i{q}", f"type{v}") for q, v in enumerate(types)])
    duration = gp.Parameter(m, "duration", domain=i, records=np.array(data["TASK_DUR_M1"]))
    setup = gp.Parameter(m, "setup", domain=[k, a, b], records=setups)

    on = gp.Variable(m, "on", type="binary", domain=[i, k], description="task i is done on machine k")
    follow = gp.Variable(m, "follow", type="integer", domain=[k, a, b], description="times b comes right after a")
    first = gp.Variable(m, "first", type="binary", domain=[k, a])
    last = gp.Variable(m, "last", type="binary", domain=[k, a])
    source = gp.Variable(m, "source", type="positive", domain=[k, a])
    flow = gp.Variable(m, "flow", type="positive", domain=[k, a, b], description="proves that the types are connected")
    makespan = gp.Variable(m, "makespan", type="positive")
    follow.up[k, a, b] = n_tasks
    follow.fx[k, a, b].where[setup[k, a, b] < 0] = 0

    one_machine = gp.Equation(m, "one_machine", domain=i)
    one_machine[i] = gp.Sum(k, on[i, k]) == 1
    amount = gp.Sum(of_type[i, a], on[i, k])
    into = gp.Equation(m, "into", domain=[k, a])
    into[k, a] = first[k, a] + gp.Sum(b, follow[k, b, a]) == amount
    out = gp.Equation(m, "out", domain=[k, a])
    out[k, a] = last[k, a] + gp.Sum(b, follow[k, a, b]) == amount
    one_first = gp.Equation(m, "one_first", domain=k)
    one_first[k] = gp.Sum(a, first[k, a]) <= 1
    connected = gp.Equation(m, "connected", domain=[k, a])
    connected[k, a] = source[k, a] + gp.Sum(b, flow[k, b, a]) - gp.Sum(b, flow[k, a, b]) == amount
    source_limit = gp.Equation(m, "source_limit", domain=[k, a])
    source_limit[k, a] = source[k, a] <= n_tasks * first[k, a]
    flow_limit = gp.Equation(m, "flow_limit", domain=[k, a, b])
    flow_limit[k, a, b] = flow[k, a, b] <= n_tasks * follow[k, a, b]
    busy = gp.Equation(m, "busy", domain=k)
    busy[k] = makespan >= gp.Sum(i, duration[i] * on[i, k]) + gp.Sum((a, b), setup[k, a, b] * follow[k, a, b])

    model = gp.Model(m, "setup_times", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
