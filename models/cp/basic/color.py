"""Colouring a map of six countries with four colours (cp/basic/color.py)."""

import gamspy as gp

COUNTRIES = ["Belgium", "Denmark", "France", "Germany", "Luxembourg", "Netherlands"]
BORDERS = [
    ("Belgium", "France"),
    ("Belgium", "Germany"),
    ("Belgium", "Netherlands"),
    ("Belgium", "Luxembourg"),
    ("Denmark", "Germany"),
    ("France", "Germany"),
    ("France", "Luxembourg"),
    ("Germany", "Luxembourg"),
    ("Germany", "Netherlands"),
]


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=COUNTRIES)
    n2 = gp.Alias(m, "n2", alias_with=n)
    k = gp.Set(m, "k", records=["Yellow", "Red", "Green", "Blue"])
    border = gp.Set(m, "border", domain=[n, n2], records=BORDERS)
    x = gp.Variable(m, "x", type="binary", domain=[n, k], description="country n gets colour k")
    one_color = gp.Equation(m, "one_color", domain=n)
    one_color[n] = gp.Sum(k, x[n, k]) == 1
    differ = gp.Equation(m, "differ", domain=[n, n2, k])
    differ[border[n, n2], k] = x[n, k] + x[n2, k] <= 1

    model = gp.Model(m, "color", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=1))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    color = {q.n: q.k for q in x.records.itertuples() if q.level > 0.5}
    return {
        "objective": 0,  # feasibility problem
        "conflicts": sum(color[a] == color[b] for a, b in BORDERS),
        "color": color,
    }


if __name__ == "__main__":
    print(solve())
