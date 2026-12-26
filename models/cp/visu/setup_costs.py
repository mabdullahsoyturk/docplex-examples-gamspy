"""Fewest long setups when 50 tasks of 10 types go to two machines (cp/visu/setup_costs.py).

A setup of 30 or more between consecutive tasks is long. Only the types matter, so the model counts per machine how
often a task of type a is followed by a task of type b. Such counts form a sequence exactly if they are balanced
at every type and all types used are connected, as for an Eulerian path.
"""

import json
from collections import Counter
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "setup_costs.json"


def solve():
    data = json.loads(DATA.read_text())
    setups = np.array([data["SETUP_M1"], data["SETUP_M2"]])
    n_types = setups.shape[1]
    count = Counter(data["TASK_TYPE"])
    n_tasks = len(data["TASK_TYPE"])

    m = gp.Container()
    k = gp.Set(m, "k", records=["M1", "M2"], description="machines")
    a = gp.Set(m, "a", records=[f"type{q}" for q in range(n_types)], description="task types")
    b = gp.Alias(m, "b", alias_with=a)
    tasks = gp.Parameter(m, "tasks", domain=a, records=[(f"type{q}", n) for q, n in count.items()])
    setup = gp.Parameter(m, "setup", domain=[k, a, b], records=setups)

    amount = gp.Variable(m, "amount", type="integer", domain=[k, a], description="tasks of type a on machine k")
    follow = gp.Variable(m, "follow", type="integer", domain=[k, a, b], description="times b comes right after a")
    first = gp.Variable(m, "first", type="binary", domain=[k, a])
    last = gp.Variable(m, "last", type="binary", domain=[k, a])
    flow = gp.Variable(m, "flow", type="positive", domain=[k, a, b], description="proves that the types are connected")
    follow.up[k, a, b] = n_tasks

    split = gp.Equation(m, "split", domain=a)
    split[a] = gp.Sum(k, amount[k, a]) == tasks[a]
    into = gp.Equation(m, "into", domain=[k, b])
    into[k, b] = first[k, b] + gp.Sum(a, follow[k, a, b]) == amount[k, b]
    out = gp.Equation(m, "out", domain=[k, a])
    out[k, a] = last[k, a] + gp.Sum(b, follow[k, a, b]) == amount[k, a]
    one_first = gp.Equation(m, "one_first", domain=k)
    one_first[k] = gp.Sum(a, first[k, a]) <= 1
    # every task consumes one unit of flow that enters at the first type
    connected = gp.Equation(m, "connected", domain=[k, a])
    source = gp.Variable(m, "source", type="positive", domain=[k, a])
    connected[k, a] = source[k, a] + gp.Sum(b, flow[k, b, a]) - gp.Sum(b, flow[k, a, b]) == amount[k, a]
    source_limit = gp.Equation(m, "source_limit", domain=[k, a])
    source_limit[k, a] = source[k, a] <= n_tasks * first[k, a]
    flow_limit = gp.Equation(m, "flow_limit", domain=[k, a, b])
    flow_limit[k, a, b] = flow[k, a, b] <= n_tasks * follow[k, a, b]

    model = gp.Model(
        m,
        "setup_costs",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(gp.Domain(k, a, b).where[setup[k, a, b] >= 30], follow[k, a, b]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
