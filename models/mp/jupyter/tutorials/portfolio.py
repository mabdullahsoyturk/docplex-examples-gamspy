"""Mean-variance portfolio and its efficient frontier (mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb)."""

import gamspy as gp

SECTORS = [
    "treasury",
    "hardware",
    "theater",
    "telecom",
    "brewery",
    "highways",
    "cars",
    "bank",
    "software",
    "electronics",
]
RETURNS = [5, 17, 26, 12, 8, 9, 7, 6, 31, 21]
NORTH_AMERICA = SECTORS[:4]
COVARIANCE = [
    [0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 19, -2, 4, 1, 1, 1, 0.5, 10, 5],
    [0, -2, 28, 1, 2, 1, 1, 0, -2, -1],
    [0, 4, 1, 22, 0, 1, 2, 0, 3, 4],
    [0, 1, 2, 0, 4, -1.5, -2, -1, 1, 1],
    [0, 1, 1, 1, -1.5, 3.5, 2, 0.5, 1, 1.5],
    [0, 1, 1, 2, -2, 2, 5, 0.5, 1, 2.5],
    [0, 0.5, 0, 0, -1, 0.5, 0.5, 1, 0.5, 0.5],
    [0, 10, -2, 3, 1, 1, 1, 0.5, 25, 8],
    [0, 5, -1, 4, 1, 1.5, 2.5, 0.5, 8, 16],
]
MAX_FRACTION, MIN_NORTH_AMERICA = 0.3, 0.4


def solve():
    m = gp.Container()
    s = gp.Set(m, "s", records=SECTORS)
    s2 = gp.Alias(m, "s2", alias_with=s)
    north = gp.Set(m, "north", domain=s, records=NORTH_AMERICA)
    ret = gp.Parameter(m, "ret", domain=s, records=list(zip(SECTORS, RETURNS)))
    cov = gp.Parameter(
        m,
        "cov",
        domain=[s, s],
        records=[(a, b, v) for a, row in zip(SECTORS, COVARIANCE) for b, v in zip(SECTORS, row)],
    )
    target = gp.Parameter(m, "target", records=9)
    x = gp.Variable(m, "x", type="positive", domain=s, description="fraction of the wealth")
    x.up[s] = MAX_FRACTION
    invest = gp.Equation(m, "invest")
    invest[...] = gp.Sum(s, x[s]) == 1
    north_america = gp.Equation(m, "north_america")
    north_america[...] = gp.Sum(north, x[north]) >= MIN_NORTH_AMERICA
    min_return = gp.Equation(m, "min_return")
    min_return[...] = gp.Sum(s, ret[s] * x[s]) >= target
    model = gp.Model(
        m,
        "portfolio",
        equations=[invest, north_america, min_return],
        problem="QCP",
        sense="min",
        objective=gp.Sum((s, s2), cov[s, s2] * x[s] * x[s2]),
    )

    def variance(value):
        target[...] = value
        model.solve(solver="cplex", solver_options={"barqcpepcomp": 1e-10, "barepcomp": 1e-10})
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
        return model.objective_value

    return {"objective": variance(9), "frontier": [variance(r) for r in range(5, 21)]}


if __name__ == "__main__":
    print(solve())
