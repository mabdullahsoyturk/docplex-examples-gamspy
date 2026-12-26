"""Small transportation problem (mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb).

As upstream, the arcs without a listed cost, 1-4 and 2-3, are free. The notebook first sets the total cost as
objective and later overwrites it with the cost of a single arc because the sum lost its index; the model here
minimises the total cost, as described in the text.
"""

import gamspy as gp

CAPACITIES = [("n1", 15), ("n2", 20)]
DEMANDS = [("n3", 7), ("n4", 10), ("n5", 15)]
COSTS = [("n1", "n3", 2), ("n1", "n5", 4), ("n2", "n4", 5), ("n2", "n5", 3)]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[row[0] for row in CAPACITIES], description="sources")
    j = gp.Set(m, "j", records=[row[0] for row in DEMANDS], description="targets")
    capacity = gp.Parameter(m, "capacity", domain=i, records=CAPACITIES)
    demand = gp.Parameter(m, "demand", domain=j, records=DEMANDS)
    cost = gp.Parameter(m, "cost", domain=[i, j], records=COSTS)
    x = gp.Variable(m, "x", type="positive", domain=[i, j])
    supply = gp.Equation(m, "supply", domain=i)
    supply[i] = gp.Sum(j, x[i, j]) <= capacity[i]
    meet = gp.Equation(m, "meet", domain=j)
    meet[j] = gp.Sum(i, x[i, j]) >= demand[j]
    model = gp.Model(
        m,
        "transportation",
        equations=[supply, meet],
        problem="LP",
        sense="min",
        objective=gp.Sum((i, j), cost[i, j] * x[i, j]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
