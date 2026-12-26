"""Facility supply with cut and lazy constraint generation (mp/callbacks/cut_callback.py, lazy_callback.py).

The user-cut callback becomes a cutting-plane loop on the LP relaxation (violated cuts
supply <= used are added, then the MIP is solved); the lazy-constraint callback becomes a loop over MIPs
that adds the violated capacity constraints until the solution is feasible.
"""

import gamspy as gp

FIXED_COSTS = [480, 200, 320, 340, 300]
SUPPLY_COSTS = [
    [24, 74, 31, 51, 84],
    [57, 54, 86, 61, 68],
    [57, 67, 29, 91, 71],
    [54, 54, 65, 82, 94],
    [98, 81, 16, 61, 27],
    [13, 92, 34, 94, 87],
    [54, 72, 41, 12, 78],
    [54, 64, 65, 89, 89],
]


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(len(SUPPLY_COSTS))], description="clients")
    loc = gp.Set(m, "loc", records=[f"l{k}" for k in range(len(FIXED_COSTS))], description="locations")
    fixed = gp.Parameter(m, "fixed", domain=loc, records=[(f"l{k}", v) for k, v in enumerate(FIXED_COSTS)])
    cost = gp.Parameter(
        m,
        "cost",
        domain=[c, loc],
        records=[(f"c{i}", f"l{k}", v) for i, row in enumerate(SUPPLY_COSTS) for k, v in enumerate(row)],
    )
    cuts = gp.Set(m, "cuts", domain=[c, loc], description="cuts added so far")
    lazy = gp.Set(m, "lazy", domain=loc, description="lazy constraints added so far")

    used = gp.Variable(m, "used", type="binary", domain=loc)
    supply = gp.Variable(m, "supply", type="positive", domain=[c, loc])
    supply.up[c, loc] = 1

    served = gp.Equation(m, "served", domain=c)
    served[c] = gp.Sum(loc, supply[c, loc]) == 1
    capacity = gp.Equation(m, "capacity", domain=loc)
    capacity[loc] = gp.Sum(c, supply[c, loc]) <= (gp.Card(c) - 1) * used[loc]
    cut = gp.Equation(m, "cut", domain=[c, loc])
    cut[c, loc].where[cuts[c, loc]] = supply[c, loc] <= used[loc]
    lazy_capacity = gp.Equation(m, "lazy_capacity", domain=loc)
    lazy_capacity[loc].where[lazy[loc]] = gp.Sum(c, supply[c, loc]) <= (gp.Card(c) - 1) * used[loc]
    total = gp.Sum(loc, fixed[loc] * used[loc]) + gp.Sum((c, loc), cost[c, loc] * supply[c, loc])

    exact = gp.Options(relative_optimality_gap=0, threads=1)
    root = gp.Model(m, "root", equations=[served, capacity, cut], problem="RMIP", sense="min", objective=total)
    with_cuts = gp.Model(m, "with_cuts", equations=[served, capacity, cut], problem="MIP", sense="min", objective=total)
    bounds = []
    while True:
        root.solve()
        assert root.status == gp.ModelStatus.OptimalGlobal
        bounds.append(root.objective_value)
        before = len(cuts)
        cuts[c, loc].where[supply.l[c, loc] > used.l[loc] + 1e-6] = True
        if len(cuts) == before:
            break
    with_cuts.solve(options=exact)
    assert with_cuts.status == gp.ModelStatus.OptimalGlobal

    relaxed = gp.Model(m, "relaxed", equations=[served, lazy_capacity], problem="MIP", sense="min", objective=total)
    while True:
        relaxed.solve(options=exact)
        assert relaxed.status == gp.ModelStatus.OptimalGlobal
        before = len(lazy)
        lazy[loc].where[gp.Sum(c, supply.l[c, loc]) > (gp.Card(c) - 1) * used.l[loc] + 1e-6] = True
        if len(lazy) == before:
            break
    return {
        "objective": with_cuts.objective_value,
        "lazy_objective": relaxed.objective_value,
        "fixed_cost": float(gp.Sum(loc, fixed[loc] * used[loc]).toValue()),
        "root_bounds": bounds,
        "cuts": len(cuts),
        "lazy_constraints": len(lazy),
    }


if __name__ == "__main__":
    print(solve())
