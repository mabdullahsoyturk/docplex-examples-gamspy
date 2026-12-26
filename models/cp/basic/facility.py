"""Capacitated warehouse location with single sourcing (cp/basic/facility.py)."""

import gamspy as gp
import numpy as np

WAREHOUSES = {"Bonn": (3, 480), "Bordeaux": (1, 200), "London": (2, 320), "Paris": (4, 340), "Rome": (1, 300)}
SUPPLY_COST = np.array(
    [
        [24, 74, 31, 51, 84],
        [57, 54, 86, 61, 68],
        [57, 67, 29, 91, 71],
        [54, 54, 65, 82, 94],
        [98, 81, 16, 61, 27],
        [13, 92, 34, 94, 87],
        [54, 72, 41, 12, 78],
        [54, 64, 65, 89, 89],
    ]
)


def solve():
    m = gp.Container()
    s = gp.Set(m, "s", records=[f"store{k}" for k in range(len(SUPPLY_COST))])
    w = gp.Set(m, "w", records=list(WAREHOUSES))
    capacity = gp.Parameter(m, "capacity", domain=w, records=[(k, q) for k, (q, _) in WAREHOUSES.items()])
    fixed_cost = gp.Parameter(m, "fixed_cost", domain=w, records=[(k, f) for k, (_, f) in WAREHOUSES.items()])
    supply_cost = gp.Parameter(m, "supply_cost", domain=[s, w], records=SUPPLY_COST)

    is_open = gp.Variable(m, "is_open", type="binary", domain=w)
    supply = gp.Variable(m, "supply", type="binary", domain=[s, w], description="store s is supplied by warehouse w")
    one_supplier = gp.Equation(m, "one_supplier", domain=s)
    one_supplier[s] = gp.Sum(w, supply[s, w]) == 1
    limit = gp.Equation(m, "limit", domain=w)
    limit[w] = gp.Sum(s, supply[s, w]) <= capacity[w] * is_open[w]

    model = gp.Model(
        m,
        "facility",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(w, fixed_cost[w] * is_open[w]) + gp.Sum((s, w), supply_cost[s, w] * supply[s, w]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
