"""Fixed-charge assignment solved directly and by Benders decomposition (mp/jupyter/Benders_decomposition.ipynb).

The notebook switches on CPLEX's automatic Benders strategy and an annotated one. Here the decomposition is
written out: the master chooses the open columns, one LP holds the subproblems of all rows, and every iteration
adds an optimality cut per row. As in the notebook, the first row and column of the cost table are not used.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data"
MAX_CUTS = 60


def solve():
    costs = json.loads((DATA / "benders_costs.json").read_text())["Costs"]
    rows, cols = range(1, len(costs)), range(1, len(costs[0]))
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{k}" for k in rows])
    j = gp.Set(m, "j", records=[f"j{k}" for k in cols])
    it = gp.Set(m, "it", records=[f"it{k}" for k in range(MAX_CUTS)], description="Benders iterations")
    done = gp.Set(m, "done", domain=it, description="iterations that have produced cuts")
    c = gp.Parameter(m, "c", domain=[i, j], records=[(f"i{r}", f"j{k}", costs[r][k]) for r in rows for k in cols])

    x = gp.Variable(m, "x", type="positive", domain=[i, j])
    y = gp.Variable(m, "y", type="binary", domain=j)
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(j, x[i, j]) == 1
    link = gp.Equation(m, "link", domain=[i, j])
    link[i, j] = x[i, j] - y[j] <= 0
    exact = gp.Options(relative_optimality_gap=0, threads=1)
    direct = gp.Model(
        m,
        "direct",
        equations=[assign, link],
        problem="MIP",
        sense="min",
        objective=gp.Sum((i, j), c[i, j] * x[i, j]) + gp.Sum(j, y[j]),
    )
    direct.solve(options=exact)
    assert direct.status == gp.ModelStatus.OptimalGlobal

    # subproblems for a fixed choice of columns
    y_fixed = gp.Parameter(m, "y_fixed", domain=j)
    sub_link = gp.Equation(m, "sub_link", domain=[i, j])
    sub_link[i, j] = x[i, j] <= y_fixed[j]
    sub = gp.Model(
        m, "sub", equations=[assign, sub_link], problem="LP", sense="min", objective=gp.Sum((i, j), c[i, j] * x[i, j])
    )
    # master problem with one cost estimate per row
    theta = gp.Variable(m, "theta", type="positive", domain=i)
    const = gp.Parameter(m, "const", domain=[it, i])
    slope = gp.Parameter(m, "slope", domain=[it, i, j])
    some_open = gp.Equation(m, "some_open", description="keeps every subproblem feasible")
    some_open[...] = gp.Sum(j, y[j]) >= 1
    cut = gp.Equation(m, "cut", domain=[it, i])
    cut[done[it], i] = theta[i] >= const[it, i] + gp.Sum(j, slope[it, i, j] * y[j])
    master = gp.Model(
        m,
        "master",
        equations=[some_open, cut],
        problem="MIP",
        sense="min",
        objective=gp.Sum(i, theta[i]) + gp.Sum(j, y[j]),
    )

    y_fixed[j] = 1
    lower, upper = 0.0, float("inf")
    for k in range(MAX_CUTS):
        sub.solve()
        assert sub.status == gp.ModelStatus.OptimalGlobal
        upper = min(upper, sub.objective_value + float(gp.Sum(j, y_fixed[j]).toValue()))
        if upper - lower < 1e-6:
            break
        const[f"it{k}", i] = assign.m[i]
        slope[f"it{k}", i, j] = sub_link.m[i, j]
        done[f"it{k}"] = True
        master.solve(options=exact)
        assert master.status == gp.ModelStatus.OptimalGlobal
        lower = master.objective_value
        y_fixed[j] = gp.math.Round(y.l[j])
    return {
        "objective": direct.objective_value,
        "benders_objective": upper,
        "benders_bound": lower,
        "iterations": k + 1,
    }


if __name__ == "__main__":
    print(solve())
