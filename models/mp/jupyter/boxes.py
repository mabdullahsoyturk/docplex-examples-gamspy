"""Assignment of 15 objects to 15 boxes with logical side constraints (mp/jupyter/boxes.ipynb).

Three solves: plain assignment; object 1 directly left of object 2; in addition object 6 next to object 5.
"""

import gamspy as gp

N = 15
OBJECTS = [
    (140, 6),
    (146, 8),
    (132, 14),
    (53, 28),
    (146, 4),
    (137, 13),
    (95, 12),
    (68, 9),
    (102, 18),
    (116, 8),
    (19, 29),
    (89, 15),
    (141, 4),
    (29, 4),
    (4, 28),
]


def solve():
    m = gp.Container()
    b = gp.Set(m, "b", records=[f"b{k}" for k in range(1, N + 1)], description="boxes from left to right")
    o = gp.Set(m, "o", records=[f"o{k}" for k in range(1, N + 1)], description="objects")
    distance = gp.Parameter(
        m,
        "distance",
        domain=[b, o],
        description="squared distance",
        records=[
            (f"b{k}", f"o{n}", (ox - 10 * k) ** 2 + (oy - 1) ** 2)
            for k in range(1, N + 1)
            for n, (ox, oy) in enumerate(OBJECTS, 1)
        ],
    )
    x = gp.Variable(m, "x", type="binary", domain=[b, o])
    one_object = gp.Equation(m, "one_object", domain=b)
    one_object[b] = gp.Sum(o, x[b, o]) == 1
    one_box = gp.Equation(m, "one_box", domain=o)
    one_box[o] = gp.Sum(b, x[b, o]) == 1
    left_of = gp.Equation(m, "left_of", domain=b, description="object 2 in box b needs object 1 in box b-1")
    left_of[b] = x[b, "o2"] <= x[b.lag(1), "o1"]
    next_to = gp.Equation(m, "next_to", domain=b, description="object 6 in box b needs object 5 beside it")
    next_to[b] = x[b, "o6"] <= x[b.lag(1), "o5"] + x[b.lead(1), "o5"]

    objectives = []
    for name, equations in (("plain", []), ("pair", [left_of]), ("pairs", [left_of, next_to])):
        model = gp.Model(
            m,
            name,
            equations=[one_object, one_box, *equations],
            problem="MIP",
            sense="min",
            objective=gp.Sum((b, o), distance[b, o] * x[b, o]),
        )
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
        assert model.status == gp.ModelStatus.OptimalGlobal
        objectives.append(model.objective_value)
    return {"objective": objectives[-1], "objectives": objectives}


if __name__ == "__main__":
    print(solve())
