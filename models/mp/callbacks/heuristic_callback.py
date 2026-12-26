"""Capacitated facility location with single sourcing (mp/callbacks/heuristic_callback.py, data/location.lp).

The LP file is written as an indexed model. The rounding callback only steers the search and is left out.
"""

import gamspy as gp

FIXED = [130, 150, 170, 180]
CAPACITY = [90, 110, 130, 150]
DEMAND = [10, 10, 12, 15, 15, 15, 20, 25, 30]
TRANSPORT = [
    [10, 30, 25, 55],
    [10, 25, 25, 45],
    [20, 23, 30, 40],
    [25, 10, 26, 40],
    [28, 12, 20, 29],
    [36, 19, 16, 22],
    [40, 39, 22, 27],
    [75, 65, 55, 35],
    [34, 43, 41, 62],
]


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(1, 10)], description="customers")
    f = gp.Set(m, "f", records=[f"f{k}" for k in range(1, 5)], description="facilities")
    fixed = gp.Parameter(m, "fixed", domain=f, records=[(f"f{k}", v) for k, v in enumerate(FIXED, 1)])
    capacity = gp.Parameter(m, "capacity", domain=f, records=[(f"f{k}", v) for k, v in enumerate(CAPACITY, 1)])
    demand = gp.Parameter(m, "demand", domain=c, records=[(f"c{k}", v) for k, v in enumerate(DEMAND, 1)])
    cost = gp.Parameter(
        m,
        "cost",
        domain=[c, f],
        records=[(f"c{i}", f"f{k}", v) for i, row in enumerate(TRANSPORT, 1) for k, v in enumerate(row, 1)],
    )

    x = gp.Variable(m, "x", type="binary", domain=f, description="facility is open")
    y = gp.Variable(m, "y", type="binary", domain=[c, f], description="customer is served by facility")

    limit = gp.Equation(m, "limit", domain=f)
    limit[f] = gp.Sum(c, demand[c] * y[c, f]) <= capacity[f] * x[f]
    served = gp.Equation(m, "served", domain=c)
    served[c] = gp.Sum(f, y[c, f]) == 1
    link = gp.Equation(m, "link", domain=[c, f])
    link[c, f] = y[c, f] <= x[f]

    model = gp.Model(
        m,
        "location",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(f, fixed[f] * x[f]) + gp.Sum((c, f), cost[c, f] * y[c, f]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
