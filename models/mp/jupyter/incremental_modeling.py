"""Telephone production changed step by step, ending with a relaxation (mp/jupyter/incremental_modeling.ipynb).

Data changes are parameter updates. The docplex relaxer is replaced by an elastic model: first the total
relaxation of the polishing, assembly and painting limits is minimised (the only constraints the notebook lets the
relaxer touch), then the polishing limit is raised by that amount and the profit is maximised.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=["desk", "cell", "hybrid"])
    r = gp.Set(m, "r", records=["assembly", "painting", "polishing"])
    active = gp.Set(m, "active", domain=r, records=["assembly", "painting"])
    profit = gp.Parameter(m, "profit", domain=p, records=[("desk", 12), ("cell", 20)])
    minimum = gp.Parameter(m, "minimum", domain=p, records=[("desk", 100), ("cell", 100)])
    limit = gp.Parameter(m, "limit", domain=r, records=[("assembly", 400), ("painting", 490), ("polishing", 290)])
    hours = gp.Parameter(
        m,
        "hours",
        domain=[r, p],
        records=[
            ("assembly", "desk", 0.2),
            ("assembly", "cell", 0.4),
            ("painting", "desk", 0.5),
            ("painting", "cell", 0.4),
            ("polishing", "desk", 0.6),
            ("polishing", "cell", 0.6),
            ("polishing", "hybrid", 0.3),
        ],
    )
    x = gp.Variable(m, "x", type="integer", domain=p)
    slack = gp.Variable(m, "slack", type="positive", domain=r)
    slack.up[r] = 0
    demand = gp.Equation(m, "demand", domain=p)
    demand[p] = x[p] >= minimum[p]
    capacity = gp.Equation(m, "capacity", domain=r)
    capacity[active[r]] = gp.Sum(p, hours[r, p] * x[p]) <= limit[r] + slack[r]

    def optimise(name, sense="max", objective=None):
        model = gp.Model(
            m,
            name,
            equations=[demand, capacity],
            problem="MIP",
            sense=sense,
            objective=gp.Sum(p, profit[p] * x[p]) if objective is None else objective,
        )
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
        feasible = model.status == gp.ModelStatus.OptimalGlobal
        assert feasible or model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.IntegerInfeasible)
        return model.objective_value if feasible else None

    x.up[p] = 1e6
    x.up["hybrid"] = 0
    result = {"base": optimise("base")}

    x.up["desk"], x.up["cell"] = 2000, 1000
    minimum["desk"], minimum["cell"] = 350, 350
    result["new_bounds"] = optimise("new_bounds")

    x.up["hybrid"] = 1e6
    minimum["hybrid"], profit["hybrid"] = 350, 10
    hours["assembly", "hybrid"], hours["painting", "hybrid"] = 0.2, 0.2
    result["hybrid"] = optimise("hybrid_phone")

    hours["painting", p] = 0.1
    result["faster_painting"] = optimise("faster_painting")

    active["polishing"] = True
    result["with_polishing"] = optimise("with_polishing")

    slack.up[r] = gp.SpecialValues.POSINF
    result["relaxation"] = optimise("relax", "min", gp.Sum(r, slack[r]))
    extra = {name: value for name, value in slack.toList()}
    result["relaxed_limits"] = extra
    slack.up[r] = 0
    limit["polishing"] = 290 + extra["polishing"]
    result["objective"] = optimise("relaxed_polishing")
    return result


if __name__ == "__main__":
    print(solve())
