"""Capacitated plant location with single sourcing (cp/basic/plant_location_with_*.py).

The four upstream scripts share one model; they show KPIs, a starting point, a callback and a listener. Neither
CP Optimizer nor the MIP proves optimality for all 90 customers and 30 plants within two minutes, so the first
CUSTOMERS customers are used here.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "plant_location.data"
CUSTOMERS = 40


def solve(n_customers=CUSTOMERS):
    values = np.array(DATA.read_text().split(), dtype=int)
    customers, plants = values[:2]
    cost, demands, fixed, capacities = np.split(values[2:], np.cumsum([customers * plants, customers, plants]))

    m = gp.Container()
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(n_customers)], description="customers")
    p = gp.Set(m, "p", records=[f"p{k}" for k in range(plants)], description="plants")
    supply_cost = gp.Parameter(m, "supply_cost", domain=[c, p], records=cost.reshape(customers, plants)[:n_customers])
    demand = gp.Parameter(m, "demand", domain=c, records=demands[:n_customers])
    fixed_cost = gp.Parameter(m, "fixed_cost", domain=p, records=fixed)
    capacity = gp.Parameter(m, "capacity", domain=p, records=capacities)

    is_open = gp.Variable(m, "is_open", type="binary", domain=p)
    x = gp.Variable(m, "x", type="binary", domain=[c, p], description="plant p supplies customer c")
    one_plant = gp.Equation(m, "one_plant", domain=c)
    one_plant[c] = gp.Sum(p, x[c, p]) == 1
    load = gp.Equation(m, "load", domain=p)
    load[p] = gp.Sum(c, demand[c] * x[c, p]) <= capacity[p] * is_open[p]
    link = gp.Equation(m, "link", domain=[c, p], description="implied, tightens the relaxation")
    link[c, p] = x[c, p] <= is_open[p]

    model = gp.Model(
        m,
        "plant_location",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(p, fixed_cost[p] * is_open[p]) + gp.Sum((c, p), supply_cost[c, p] * x[c, p]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
