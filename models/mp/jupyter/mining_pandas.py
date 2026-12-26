"""Five-year mining plan with royalties and blending, then with forced stops (mp/jupyter/mining_pandas.ipynb)."""

import gamspy as gp

MINES = {"mine1": (5, 1.0, 2), "mine2": (4, 0.7, 2.5), "mine3": (4, 1.5, 1.3), "mine4": (5, 0.5, 3)}
BLEND_QUALITY = [0.9, 0.8, 1.2, 0.6, 1.0]
BLEND_PRICE, MAX_WORKED, DISCOUNT = 10, 3, 0.10
FORCED_STOPS = [(1, 2), (0, 1), (1, 0), (3, 2), (2, 3), (3, 4)]  # zero-based (mine, year)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(MINES), description="mines")
    y = gp.Set(m, "y", records=[f"y{k}" for k in range(1, 6)], description="years")
    royalty = gp.Parameter(m, "royalty", domain=i, records=[(k, v[0]) for k, v in MINES.items()])
    ore_quality = gp.Parameter(m, "ore_quality", domain=i, records=[(k, v[1]) for k, v in MINES.items()])
    max_extract = gp.Parameter(m, "max_extract", domain=i, records=[(k, v[2]) for k, v in MINES.items()])
    quality = gp.Parameter(m, "quality", domain=y, records=[(f"y{k}", q) for k, q in enumerate(BLEND_QUALITY, 1)])
    discount = gp.Parameter(m, "discount", domain=y)
    discount[y] = (1 - DISCOUNT) ** (gp.Ord(y) - 1)

    work = gp.Variable(m, "work", type="binary", domain=[i, y])
    is_open = gp.Variable(m, "is_open", type="binary", domain=[i, y])
    ore = gp.Variable(m, "ore", type="positive", domain=[i, y])

    work_open = gp.Equation(m, "work_open", domain=[i, y])
    work_open[i, y] = work[i, y] <= is_open[i, y]
    stay_closed = gp.Equation(m, "stay_closed", domain=[i, y])
    stay_closed[i, y].where[~y.first] = is_open[i, y] <= is_open[i, y.lag(1)]
    max_worked = gp.Equation(m, "max_worked", domain=y)
    max_worked[y] = gp.Sum(i, work[i, y]) <= MAX_WORKED
    extract = gp.Equation(m, "extract", domain=[i, y])
    extract[i, y] = ore[i, y] <= max_extract[i] * work[i, y]
    blend = gp.Equation(m, "blend", domain=y)
    blend[y] = gp.Sum(i, ore_quality[i] * ore[i, y]) >= quality[y] * gp.Sum(i, ore[i, y])

    revenue = BLEND_PRICE * gp.Sum((i, y), discount[y] * ore[i, y])
    royalties = gp.Sum((i, y), royalty[i] * discount[y] * is_open[i, y])
    model = gp.Model(m, "mining", equations=m.getEquations(), problem="MIP", sense="max", objective=revenue - royalties)

    def optimise():
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    result = {"objective": optimise(), "revenue": float(revenue.toValue()), "royalties": float(royalties.toValue())}
    for mine, year in FORCED_STOPS:
        work.up[f"mine{mine + 1}", f"y{year + 1}"] = 0
    result["with_forced_stops"] = optimise()
    return result


if __name__ == "__main__":
    print(solve())
