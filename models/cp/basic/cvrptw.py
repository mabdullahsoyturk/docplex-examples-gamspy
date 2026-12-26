"""Vehicle routing with time windows, Solomon C101 with 25 customers (cp/basic/cvrptw.py).

The predecessor variables with sub_circuit become arc binaries; loads and start times are propagated along the
arcs with big-M constraints. Distances are cut to one decimal, as upstream.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "cvrptw_C101_25.data"


def solve():
    lines = [line.split() for line in DATA.read_text().splitlines()]
    trucks, capacity = map(int, next(q for q in lines if len(q) == 2 and q[0].isdigit()))
    rows = np.array([q for q in lines if len(q) == 7 and q[0].isdigit()], dtype=int)
    # upstream numbers the depot 0 and works in tenths; customers start with the second row
    labels = [f"n{k}" for k in range(len(rows))]
    xy = rows[:, 1:3]
    distances = np.floor(10 * np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(axis=2))) / 10

    m = gp.Container()
    i = gp.Set(m, "i", records=labels, description="depot n0 and customers")
    j = gp.Alias(m, "j", alias_with=i)
    c = gp.Set(m, "c", domain=i, records=labels[1:], description="customers")
    distance = gp.Parameter(m, "distance", domain=[i, j], records=distances)
    demand = gp.Parameter(m, "demand", domain=i, records=rows[:, 3])
    earliest = gp.Parameter(m, "earliest", domain=i, records=rows[:, 4])
    latest = gp.Parameter(m, "latest", domain=i, records=rows[:, 5])
    service = gp.Parameter(m, "service", domain=i, records=rows[:, 6])

    arc = gp.Variable(m, "arc", type="binary", domain=[i, j], description="a truck drives from i to j")
    start = gp.Variable(m, "start", type="positive", domain=i, description="start of service")
    load = gp.Variable(m, "load", type="positive", domain=i, description="load delivered up to and including i")
    arc.fx[i, i] = 0
    # arcs that cannot meet the time window of j or the return to the depot
    arc.fx[i, j].where[earliest[i] + service[i] + distance[i, j] > latest[j]] = 0
    start.lo[i] = earliest[i]
    start.up[i] = latest[i]
    start.up[c[i]] = gp.math.Min(latest[i], latest["n0"] - service[i] - distance[i, "n0"])
    load.lo[i] = demand[i]
    load.up[i] = capacity

    enter = gp.Equation(m, "enter", domain=i)
    enter[c[i]] = gp.Sum(j, arc[j, i]) == 1
    leave = gp.Equation(m, "leave", domain=i)
    leave[c[i]] = gp.Sum(j, arc[i, j]) == 1
    fleet = gp.Equation(m, "fleet")
    fleet[...] = gp.Sum(j, arc["n0", j]) <= trucks
    returns = gp.Equation(m, "returns")
    returns[...] = gp.Sum(j, arc["n0", j]) == gp.Sum(j, arc[j, "n0"])
    slack = gp.math.Max(0, latest[i] + service[i] + distance[i, j] - earliest[j])
    time = gp.Equation(m, "time", domain=[i, j])
    time[i, j].where[c[j]] = start[j] >= start[i] + service[i] + distance[i, j] - slack * (1 - arc[i, j])
    loads = gp.Equation(m, "loads", domain=[i, j])
    loads[i, j].where[c[i] & c[j]] = load[j] >= load[i] + demand[j] - capacity * (1 - arc[i, j])
    start.fx["n0"] = 0

    model = gp.Model(
        m,
        "cvrptw",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum((i, j), distance[i, j] * arc[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=600))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "trucks": round(arc.toDense()[0].sum())}


if __name__ == "__main__":
    print(solve())
