"""Cutting stock by column generation (mp/workflow/cutstock.py).

The master LP is solved over the generated patterns; the pricing knapsack uses its duals.
"""

import gamspy as gp

ROLL_WIDTH = 110
ITEMS = [("item1", 20, 48), ("item2", 45, 35), ("item3", 50, 24), ("item4", 55, 10), ("item5", 75, 8)]
MAX_PATTERNS = 100


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[row[0] for row in ITEMS])
    p = gp.Set(m, "p", records=[f"p{k}" for k in range(1, MAX_PATTERNS + 1)], description="possible patterns")
    pp = gp.Set(
        m, "pp", domain=p, records=[f"p{k}" for k in range(1, len(ITEMS) + 1)], description="generated patterns"
    )
    size = gp.Parameter(m, "size", domain=i, records=[(n, s) for n, s, _ in ITEMS])
    demand = gp.Parameter(m, "demand", domain=i, records=[(n, d) for n, _, d in ITEMS])
    filled = gp.Parameter(m, "filled", domain=[p, i], records=[(f"p{k}", row[0], 1) for k, row in enumerate(ITEMS, 1)])
    dual = gp.Parameter(m, "dual", domain=i)

    cut = gp.Variable(m, "cut", type="positive", domain=p)
    fill = gp.Equation(m, "fill", domain=i)
    fill[i] = gp.Sum(pp, filled[pp, i] * cut[pp]) >= demand[i]
    master = gp.Model(m, "master", equations=[fill], problem="LP", sense="min", objective=gp.Sum(pp, cut[pp]))

    use = gp.Variable(m, "use", type="integer", domain=i)
    width = gp.Equation(m, "width")
    width[...] = gp.Sum(i, size[i] * use[i]) <= ROLL_WIDTH
    pricing = gp.Model(
        m, "pricing", equations=[width], problem="MIP", sense="min", objective=1 - gp.Sum(i, dual[i] * use[i])
    )

    for k in range(len(ITEMS) + 1, MAX_PATTERNS + 1):
        master.solve()
        assert master.status == gp.ModelStatus.OptimalGlobal
        dual[i] = fill.m[i]
        pricing.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
        assert pricing.status == gp.ModelStatus.OptimalGlobal
        if pricing.objective_value > -1e-6:
            break
        filled[f"p{k}", i] = gp.math.Round(use.l[i])
        pp[f"p{k}"] = True
    return {"objective": master.objective_value, "patterns": len(pp), "reduced_cost": pricing.objective_value}


if __name__ == "__main__":
    print(solve())
