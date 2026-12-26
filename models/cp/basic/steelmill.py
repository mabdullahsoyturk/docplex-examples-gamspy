"""Steel mill slab design: orders to slabs with least loss (cp/basic/steelmill.py, cp/jupyter/SteelMill.ipynb).

pack/element are written with assignment binaries and one capacity choice per slab (0 for an unused slab).
"""

import gamspy as gp

ORDERS = [(22, 5), (9, 3), (9, 4), (8, 5), (8, 7), (6, 3), (5, 6), (3, 0), (3, 2), (3, 3), (2, 1), (2, 5)]
SLAB_WEIGHTS = [11, 13, 16, 17, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 33, 34, 40, 43, 45]
MAX_COLORS = 2


def solve():
    m = gp.Container()
    o = gp.Set(m, "o", records=[f"o{k}" for k in range(1, 13)], description="orders")
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(1, 13)], description="slabs")
    k = gp.Set(m, "k", records=[0, *SLAB_WEIGHTS], description="slab weights, 0 for no slab")
    c = gp.Set(m, "c", records=[f"c{q}" for q in sorted({q for _, q in ORDERS})], description="colours")
    has_color = gp.Set(
        m, "has_color", domain=[o, c], records=[(f"o{n}", f"c{q}") for n, (_, q) in enumerate(ORDERS, 1)]
    )
    weight = gp.Parameter(m, "weight", domain=o, records=[(f"o{n}", w) for n, (w, _) in enumerate(ORDERS, 1)])

    x = gp.Variable(m, "x", type="binary", domain=[o, s], description="order o is made from slab s")
    y = gp.Variable(m, "y", type="binary", domain=[s, k], description="slab s has weight k")
    z = gp.Variable(m, "z", type="binary", domain=[c, s], description="colour c occurs in slab s")

    assign = gp.Equation(m, "assign", domain=o)
    assign[o] = gp.Sum(s, x[o, s]) == 1
    size = gp.Equation(m, "size", domain=s)
    size[s] = gp.Sum(k, y[s, k]) == 1
    capacity = gp.Equation(m, "capacity", domain=s)
    capacity[s] = gp.Sum(o, weight[o] * x[o, s]) <= gp.Sum(k, k.val * y[s, k])
    color = gp.Equation(m, "color", domain=[o, c, s])
    color[has_color[o, c], s] = x[o, s] <= z[c, s]
    max_colors = gp.Equation(m, "max_colors", domain=s)
    max_colors[s] = gp.Sum(c, z[c, s]) <= MAX_COLORS

    model = gp.Model(
        m,
        "steelmill",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum((s, k), k.val * y[s, k]) - gp.Sum((o, s), weight[o] * x[o, s]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
