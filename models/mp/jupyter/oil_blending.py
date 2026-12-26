"""Oil blending with advertising that raises the demand (mp/jupyter/oil_blending.ipynb)."""

import gamspy as gp

GASOLINES = {"super": (3000, 70, 10, 1), "regular": (2000, 60, 8, 2), "diesel": (1000, 50, 6, 1)}
OILS = {"crude1": (5000, 45, 12, 0.5), "crude2": (5000, 35, 6, 2), "crude3": (5000, 25, 8, 3)}
PRODUCTION_COST, MAX_PRODUCTION, ADVERT_RETURN = 4, 14000, 10


def solve():
    m = gp.Container()
    g = gp.Set(m, "g", records=list(GASOLINES))
    o = gp.Set(m, "o", records=list(OILS))
    ga = gp.Set(m, "ga", records=["demand", "price", "octane", "lead"])
    oa = gp.Set(m, "oa", records=["capacity", "price", "octane", "lead"])
    gas = gp.Parameter(
        m,
        "gas",
        domain=[g, ga],
        records=[(k, a, x) for k, row in GASOLINES.items() for a, x in zip(["demand", "price", "octane", "lead"], row)],
    )
    oil = gp.Parameter(
        m,
        "oil",
        domain=[o, oa],
        records=[(k, a, x) for k, row in OILS.items() for a, x in zip(["capacity", "price", "octane", "lead"], row)],
    )
    blend = gp.Variable(m, "blend", type="positive", domain=[o, g], description="barrels of oil o in gasoline g")
    advert = gp.Variable(m, "advert", type="positive", domain=g)

    demand = gp.Equation(m, "demand", domain=g)
    demand[g] = gp.Sum(o, blend[o, g]) == gas[g, "demand"] + ADVERT_RETURN * advert[g]
    capacity = gp.Equation(m, "capacity", domain=o)
    capacity[o] = gp.Sum(g, blend[o, g]) <= oil[o, "capacity"]
    octane = gp.Equation(m, "octane", domain=g)
    octane[g] = gp.Sum(o, (oil[o, "octane"] - gas[g, "octane"]) * blend[o, g]) >= 0
    lead = gp.Equation(m, "lead", domain=g)
    lead[g] = gp.Sum(o, (oil[o, "lead"] - gas[g, "lead"]) * blend[o, g]) <= 0
    production = gp.Equation(m, "production")
    production[...] = gp.Sum((o, g), blend[o, g]) <= MAX_PRODUCTION

    revenue = gp.Sum((o, g), gas[g, "price"] * blend[o, g])
    oil_cost = gp.Sum((o, g), oil[o, "price"] * blend[o, g])
    production_cost = PRODUCTION_COST * gp.Sum((o, g), blend[o, g])
    advert_cost = gp.Sum(g, advert[g])
    model = gp.Model(
        m,
        "oil_blending",
        equations=m.getEquations(),
        problem="LP",
        sense="max",
        objective=revenue - oil_cost - production_cost - advert_cost,
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "revenue": float(revenue.toValue()),
        "oil_cost": float(oil_cost.toValue()),
        "production_cost": float(production_cost.toValue()),
        "advert_cost": float(advert_cost.toValue()),
    }


if __name__ == "__main__":
    print(solve())
