"""Pasta production with inside and outside production (mp/modeling/production.py)."""

import gamspy as gp

PRODUCTS = [("kluski", 100, 0.6, 0.8), ("capellini", 200, 0.8, 0.9), ("fettucine", 300, 0.3, 0.4)]
RESOURCES = [("flour", 20), ("eggs", 40)]
CONSUMPTION = [
    ("kluski", "flour", 0.5),
    ("kluski", "eggs", 0.2),
    ("capellini", "flour", 0.4),
    ("capellini", "eggs", 0.4),
    ("fettucine", "flour", 0.3),
    ("fettucine", "eggs", 0.6),
]


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=[row[0] for row in PRODUCTS])
    r = gp.Set(m, "r", records=[row[0] for row in RESOURCES])
    demand = gp.Parameter(m, "demand", domain=p, records=[(n, d) for n, d, _, _ in PRODUCTS])
    inside_cost = gp.Parameter(m, "inside_cost", domain=p, records=[(n, c) for n, _, c, _ in PRODUCTS])
    outside_cost = gp.Parameter(m, "outside_cost", domain=p, records=[(n, c) for n, _, _, c in PRODUCTS])
    capacity = gp.Parameter(m, "capacity", domain=r, records=RESOURCES)
    consumption = gp.Parameter(m, "consumption", domain=[p, r], records=CONSUMPTION)

    inside = gp.Variable(m, "inside", type="positive", domain=p)
    outside = gp.Variable(m, "outside", type="positive", domain=p)

    meet_demand = gp.Equation(m, "meet_demand", domain=p)
    meet_demand[p] = inside[p] + outside[p] >= demand[p]
    limit = gp.Equation(m, "limit", domain=r)
    limit[r] = gp.Sum(p, consumption[p, r] * inside[p]) <= capacity[r]

    total_inside = gp.Sum(p, inside_cost[p] * inside[p])
    total_outside = gp.Sum(p, outside_cost[p] * outside[p])
    model = gp.Model(
        m,
        "production",
        equations=[meet_demand, limit],
        problem="LP",
        sense="min",
        objective=total_inside + total_outside,
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "inside_cost": float(total_inside.toValue()),
        "outside_cost": float(total_outside.toValue()),
        "inside": dict(inside.records[["p", "level"]].itertuples(index=False)),
    }


if __name__ == "__main__":
    print(solve())
