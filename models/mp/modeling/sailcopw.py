"""Boat production planning with a piecewise linear production cost (mp/modeling/sailcopw.py).

The convex piecewise cost (regular rate up to the capacity, extra rate above it) is modelled by
splitting production into regular and extra boats.
"""

import gamspy as gp

DEMAND = [40, 60, 75, 25]
REGULAR_COST, EXTRA_COST, CAPACITY = 400, 450, 40
INITIAL_INVENTORY, INVENTORY_COST = 10, 20


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, len(DEMAND) + 1))
    demand = gp.Parameter(m, "demand", domain=t, records=[(n, d) for n, d in enumerate(DEMAND, 1)])

    regular = gp.Variable(m, "regular", type="positive", domain=t)
    extra = gp.Variable(m, "extra", type="positive", domain=t)
    inv = gp.Variable(m, "inv", type="positive", domain=t, description="inventory at the end of the period")
    regular.up[t] = CAPACITY

    balance = gp.Equation(m, "balance", domain=t)
    initial = gp.Number(INITIAL_INVENTORY).where[t.first]
    balance[t] = inv[t.lag(1)] + initial + regular[t] + extra[t] == demand[t] + inv[t]

    boat_cost = gp.Sum(t, REGULAR_COST * regular[t] + EXTRA_COST * extra[t])
    inventory_cost = gp.Sum(t, INVENTORY_COST * inv[t])
    model = gp.Model(
        m, "sailcopw", equations=[balance], problem="LP", sense="min", objective=boat_cost + inventory_cost
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "boats": {r["t"]: r["level"] for _, r in regular.records.iterrows()},
        "extra": {r["t"]: r["level"] for _, r in extra.records.iterrows()},
        "piecewise_cost": float(boat_cost.toValue()),
        "inventory_cost": float(inventory_cost.toValue()),
    }


if __name__ == "__main__":
    print(solve())
