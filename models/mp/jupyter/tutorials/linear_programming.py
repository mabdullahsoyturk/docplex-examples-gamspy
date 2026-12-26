"""Telephone production LP with overtime and marginal values (mp/jupyter/tutorials/Linear_Programming.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=["desk", "cell"])
    r = gp.Set(m, "r", records=["assembly", "painting"])
    profit = gp.Parameter(m, "profit", domain=p, records=[("desk", 12), ("cell", 20)])
    limit = gp.Parameter(m, "limit", domain=r, records=[("assembly", 400), ("painting", 490)])
    hours = gp.Parameter(
        m,
        "hours",
        domain=[r, p],
        records=[
            ("assembly", "desk", 0.2),
            ("assembly", "cell", 0.4),
            ("painting", "desk", 0.5),
            ("painting", "cell", 0.4),
        ],
    )
    x = gp.Variable(m, "x", type="positive", domain=p)
    overtime = gp.Variable(m, "overtime", type="positive", description="extra assembly hours")
    overtime.up[...] = 0
    x.lo[p] = 100
    capacity = gp.Equation(m, "capacity", domain=r)
    capacity[r] = gp.Sum(p, hours[r, p] * x[p]) <= limit[r] + overtime.where[gp.Ord(r) == 1]
    model = gp.Model(
        m,
        "telephone",
        equations=[capacity],
        problem="LP",
        sense="max",
        objective=gp.Sum(p, profit[p] * x[p]) - 2 * overtime,
    )

    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    result = {"objective": model.objective_value, "production": x.toDict()}

    x.lo["desk"] = 1100
    model.solve()
    assert model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution)
    result["infeasible_with_1100_desk"] = True
    x.lo["desk"] = 100

    overtime.up[...] = 40
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    result["with_overtime"] = model.objective_value

    limit["assembly"] = 440
    overtime.up[...] = 0
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    result["assembly_440"] = model.objective_value
    result["reduced_costs"] = dict(zip(x.records["p"], x.records["marginal"].abs()))
    return result


if __name__ == "__main__":
    print(solve())
