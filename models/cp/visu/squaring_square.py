"""Tiling a square with smaller squares (cp/visu/squaring_square.py).

Upstream fills a 112 x 112 square with 21 different squares, which is out of reach for a MIP. Here a 13 x 13 square is
filled with 11 squares. One binary per square and position; every cell is covered exactly once.
"""

from collections import Counter

import gamspy as gp

SIZE = 13
SQUARES = [7, 6, 6, 4, 3, 3, 2, 2, 2, 1, 1]


def solve():
    m = gp.Container()
    x = gp.Set(m, "x", records=range(SIZE), description="columns")
    y = gp.Alias(m, "y", alias_with=x)
    x2 = gp.Alias(m, "x2", alias_with=x)
    y2 = gp.Alias(m, "y2", alias_with=x)
    s = gp.Set(m, "s", records=sorted(set(SQUARES)), description="side lengths")
    amount = gp.Parameter(m, "amount", domain=s, records=list(Counter(SQUARES).items()))
    place = gp.Variable(m, "place", type="binary", domain=[s, x, y], description="square s has its corner at (x, y)")
    place.fx[s, x, y].where[(x.val + s.val > SIZE) | (y.val + s.val > SIZE)] = 0

    use_all = gp.Equation(m, "use_all", domain=s)
    use_all[s] = gp.Sum((x, y), place[s, x, y]) == amount[s]
    cover = gp.Equation(m, "cover", domain=[x, y])
    inside = (x2.val <= x.val) & (x2.val > x.val - s.val) & (y2.val <= y.val) & (y2.val > y.val - s.val)
    cover[x, y] = gp.Sum(gp.Domain(s, x2, y2).where[inside], place[s, x2, y2]) == 1

    model = gp.Model(m, "squares", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=1))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    placed = [(int(q.s), int(q.x), int(q.y)) for q in place.records.itertuples() if q.level > 0.5]
    cells = [(a + i, b + j) for size, a, b in placed for i in range(size) for j in range(size)]
    return {
        "objective": 0,  # feasibility problem
        "squares": sorted((size for size, _, _ in placed), reverse=True),
        "covered_cells": len(set(cells)),
        "overlapping_cells": len(cells) - len(set(cells)),
        "placed": placed,
    }


if __name__ == "__main__":
    print(solve())
