"""Truck loading with configurable containers (cp/basic/truck_fleet.py, cp/jupyter/truck_fleet.ipynb).

Upstream sequences 15 deliveries. Each configuration is used in one contiguous block and a change costs money, so
the order of the deliveries matters only through the order of the configurations: the MIP picks deliveries per
customer with a configuration each and a cheapest path through the configurations used. The two objectives
(cost, number of deliveries) are minimised one after the other.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "truck_fleet.json"
MAX_DELIVERIES = 15


def solve():
    data = json.loads(DATA.read_text())
    configurations = data["TRUCK_CONFIGURATIONS"]
    orders = data["CUSTOMER_ORDERS"]
    n_customers = 1 + max(q[0] for q in orders)

    m = gp.Container()
    k = gp.Set(m, "k", records=[f"k{q}" for q in range(len(configurations))], description="configurations")
    k2 = gp.Alias(m, "k2", alias_with=k)
    o = gp.Set(m, "o", records=[f"o{q}" for q in range(len(orders))], description="orders")
    c = gp.Set(m, "c", records=[f"c{q}" for q in range(n_customers)], description="customers")
    d = gp.Set(m, "d", records=[f"d{q}" for q in range(8)], description="possible deliveries of a customer")
    owner = gp.Set(m, "owner", domain=[o, c], records=[(f"o{n}", f"c{q[0]}") for n, q in enumerate(orders)])
    allowed = gp.Set(
        m,
        "allowed",
        domain=[o, k],
        records=[(f"o{n}", f"k{q}") for n, o_ in enumerate(orders) for q in data["ALLOWED_CONTAINER_CONFIGS"][o_[2]]],
    )
    volume = gp.Parameter(m, "volume", domain=o, records=[(f"o{n}", q[1]) for n, q in enumerate(orders)])
    capacity = gp.Parameter(m, "capacity", domain=k, records=[(f"k{n}", q[0]) for n, q in enumerate(configurations)])
    truck_cost = gp.Parameter(
        m, "truck_cost", domain=k, records=[(f"k{n}", q[1]) for n, q in enumerate(configurations)]
    )
    change_cost = gp.Parameter(
        m,
        "change_cost",
        domain=[k, k2],
        records=[(f"k{a}", f"k{b}", q) for a, b, q in data["CONFIGURATION_TRANSITION_COST"]],
    )

    y = gp.Variable(m, "y", type="binary", domain=[c, d, k], description="delivery d of customer c uses config k")
    x = gp.Variable(m, "x", type="binary", domain=[o, d], description="order o goes with delivery d")
    used = gp.Variable(m, "used", type="binary", domain=k)
    follows = gp.Variable(m, "follows", type="binary", domain=[k, k2], description="config k2 comes right after k")
    first = gp.Variable(m, "first", type="binary", domain=k)
    last = gp.Variable(m, "last", type="binary", domain=k)
    position = gp.Variable(m, "position", type="positive", domain=k)
    position.up[k] = len(configurations)
    follows.fx[k, k] = 0

    assign = gp.Equation(m, "assign", domain=o)
    assign[o] = gp.Sum(d, x[o, d]) == 1
    one_config = gp.Equation(m, "one_config", domain=[c, d])
    one_config[c, d] = gp.Sum(k, y[c, d, k]) <= 1
    load = gp.Equation(m, "load", domain=[c, d])
    load[c, d] = gp.Sum(owner[o, c], volume[o] * x[o, d]) <= gp.Sum(k, capacity[k] * y[c, d, k])
    compatible = gp.Equation(m, "compatible", domain=[o, c, d])
    compatible[owner[o, c], d] = x[o, d] <= gp.Sum(allowed[o, k], y[c, d, k])
    no_gap = gp.Equation(m, "no_gap", domain=[c, d], description="deliveries of a customer without gaps")
    no_gap[c, d].where[gp.Ord(d) > 1] = gp.Sum(k, y[c, d, k]) <= gp.Sum(k, y[c, d.lag(1), k])
    fleet = gp.Equation(m, "fleet")
    fleet[...] = gp.Sum((c, d, k), y[c, d, k]) <= MAX_DELIVERIES
    not_empty = gp.Equation(m, "not_empty", domain=[c, d])
    not_empty[c, d] = gp.Sum(k, y[c, d, k]) <= gp.Sum(owner[o, c], x[o, d])

    is_used = gp.Equation(m, "is_used", domain=[c, d, k])
    is_used[c, d, k] = y[c, d, k] <= used[k]
    really_used = gp.Equation(m, "really_used", domain=k)
    really_used[k] = used[k] <= gp.Sum((c, d), y[c, d, k])
    enter = gp.Equation(m, "enter", domain=k)
    enter[k] = first[k] + gp.Sum(k2, follows[k2, k]) == used[k]
    leave = gp.Equation(m, "leave", domain=k)
    leave[k] = last[k] + gp.Sum(k2, follows[k, k2]) == used[k]
    one_first = gp.Equation(m, "one_first")
    one_first[...] = gp.Sum(k, first[k]) == 1
    path = gp.Equation(m, "path", domain=[k, k2], description="no cycles")
    path[k, k2].where[gp.Ord(k) != gp.Ord(k2)] = position[k2] >= position[k] + 1 - (len(configurations) + 1) * (
        1 - follows[k, k2]
    )

    cost = gp.Sum((c, d, k), truck_cost[k] * y[c, d, k]) + gp.Sum((k, k2), change_cost[k, k2] * follows[k, k2])
    options = gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600)
    cheapest = gp.Model(m, "cheapest", equations=m.getEquations(), problem="MIP", sense="min", objective=cost)
    cheapest.solve(options=options)
    assert cheapest.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    best = round(cheapest.objective_value)
    keep_cost = gp.Equation(m, "keep_cost")
    keep_cost[...] = cost <= best
    fewest = gp.Model(
        m,
        "fewest",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum((c, d, k), y[c, d, k]),
    )
    fewest.solve(options=options)
    assert fewest.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {"objective": best, "deliveries": round(fewest.objective_value)}


if __name__ == "__main__":
    print(solve())
