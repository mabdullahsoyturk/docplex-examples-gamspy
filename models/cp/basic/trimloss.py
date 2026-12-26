"""Trim loss: choose at most six cutting patterns and their use (cp/basic/trimloss.py).

The CP model multiplies the pattern content by the pattern usage. Here every feasible content of a roll (at
most 5 pieces, at most 100 units of waste) is enumerated and becomes one integer usage variable.
"""

from itertools import product

import gamspy as gp

ROLL_WIDTH = 2200
MAX_WASTE = 100
MAX_PIECES = 5
MAX_PATTERNS = 6
MAX_USAGE = 16
PATTERN_COST = 0.1
ROLL_COST = 1
DEMAND = (8, 16, 12, 7, 14, 16)
WIDTH = (330, 360, 380, 430, 490, 530)
MAX_REPEAT = (2, 3, 3, 5, 3, 4)


def patterns():
    for content in product(*(range(limit + 1) for limit in MAX_REPEAT)):
        width = sum(w * n for w, n in zip(WIDTH, content))
        if sum(content) <= MAX_PIECES and ROLL_WIDTH - MAX_WASTE <= width <= ROLL_WIDTH:
            yield content


def solve():
    contents = list(patterns())
    m = gp.Container()
    p = gp.Set(m, "p", records=[f"p{k}" for k in range(len(contents))], description="feasible patterns")
    o = gp.Set(m, "o", records=[f"o{k}" for k in range(len(WIDTH))], description="orders")
    demand = gp.Parameter(m, "demand", domain=o, records=[(f"o{k}", d) for k, d in enumerate(DEMAND)])
    pieces = gp.Parameter(
        m,
        "pieces",
        domain=[p, o],
        records=[(f"p{k}", f"o{n}", c) for k, content in enumerate(contents) for n, c in enumerate(content)],
        description="pieces of order o in pattern p",
    )
    rolls = gp.Variable(m, "rolls", type="integer", domain=p, description="rolls cut with pattern p")
    used = gp.Variable(m, "used", type="binary", domain=p)
    rolls.up[p] = MAX_USAGE

    cover = gp.Equation(m, "cover", domain=o)
    cover[o] = gp.Sum(p, pieces[p, o] * rolls[p]) >= demand[o]
    link = gp.Equation(m, "link", domain=p)
    link[p] = rolls[p] <= MAX_USAGE * used[p]
    limit = gp.Equation(m, "limit", description="number of distinct patterns")
    limit[...] = gp.Sum(p, used[p]) <= MAX_PATTERNS

    model = gp.Model(
        m,
        "trimloss",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(p, PATTERN_COST * used[p] + ROLL_COST * rolls[p]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "plan": {contents[int(row.p[1:])]: round(row.level) for row in rolls.records.itertuples() if row.level > 0.5},
    }


if __name__ == "__main__":
    print(solve())
