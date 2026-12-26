"""Telephone production with whole units and a machine choice (mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb).

Covers the LP/IP comparison, the small branch-and-bound example and the yes/no decision model.
"""

import gamspy as gp

EXACT = {"relative_optimality_gap": 0, "threads": 1}


def fractional_and_integer():
    m = gp.Container()
    desk, cell = (gp.Variable(m, name, type="integer") for name in ("desk", "cell"))
    desk.lo[...], cell.lo[...] = 100, 100
    assembly = gp.Equation(m, "assembly")
    assembly[...] = 0.2 * desk + 0.4 * cell <= 401
    painting = gp.Equation(m, "painting")
    painting[...] = 0.5 * desk + 0.4 * cell <= 492
    values = []
    for name, problem in (("lp", "RMIP"), ("ip", "MIP")):
        model = gp.Model(
            m, name, equations=[assembly, painting], problem=problem, sense="max", objective=12.4 * desk + 20.2 * cell
        )
        model.solve(options=gp.Options(**EXACT))
        assert model.status == gp.ModelStatus.OptimalGlobal
        values.append(model.objective_value)
    return values


def branch_and_bound_example():
    m = gp.Container()
    x, y, z = (gp.Variable(m, name, type="integer") for name in ("x", "y", "z"))
    c1, c2, c3 = (gp.Equation(m, name) for name in ("c1", "c2", "c3"))
    c1[...] = 7 * x + 2 * y + 3 * z <= 36
    c2[...] = 5 * x + 4 * y + 7 * z <= 42
    c3[...] = 2 * x + 3 * y + 5 * z <= 28
    model = gp.Model(m, "bnb", equations=[c1, c2, c3], problem="MIP", sense="max", objective=x + y + 2 * z)
    model.solve(options=gp.Options(**EXACT))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def machine_choice():
    m = gp.Container()
    p = gp.Set(m, "p", records=["desk", "cell"])
    k = gp.Set(m, "k", records=["current", "new"], description="assembly machines")
    profit = gp.Parameter(m, "profit", domain=p, records=[("desk", 12), ("cell", 20)])
    painting_hours = gp.Parameter(m, "painting_hours", domain=p, records=[("desk", 0.5), ("cell", 0.4)])
    available = gp.Parameter(m, "available", domain=k, records=[("current", 400), ("new", 430)])
    hours = gp.Parameter(
        m,
        "hours",
        domain=[k, p],
        records=[("current", "desk", 0.2), ("current", "cell", 0.4), ("new", "desk", 0.25), ("new", "cell", 0.3)],
    )
    x = gp.Variable(m, "x", type="integer", domain=[k, p])
    use = gp.Variable(m, "use", type="binary", domain=k)
    minimum = gp.Equation(m, "minimum", domain=p)
    minimum[p] = gp.Sum(k, x[k, p]) >= 100
    assembly = gp.Equation(m, "assembly", domain=k)
    assembly[k] = gp.Sum(p, hours[k, p] * x[k, p]) <= available[k] * use[k]
    painting = gp.Equation(m, "painting")
    painting[...] = gp.Sum((k, p), painting_hours[p] * x[k, p]) <= 490
    one = gp.Equation(m, "one")
    one[...] = gp.Sum(k, use[k]) == 1
    model = gp.Model(
        m,
        "machine_choice",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum((k, p), profit[p] * x[k, p]),
    )
    model.solve(options=gp.Options(**EXACT))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, {name: value > 0.5 for name, value in use.toList()}["new"]


def solve():
    lp, ip = fractional_and_integer()
    objective, new_machine = machine_choice()
    return {
        "objective": objective,
        "new_machine": bool(new_machine),
        "lp": lp,
        "ip": ip,
        "branch_and_bound": branch_and_bound_example(),
    }


if __name__ == "__main__":
    print(solve())
