"""Densest stable pattern of the Game of Life on a 6 x 6 board (mp/callbacks/branch_callback.py).

The script adds a branching callback and the notebook a MIP start; both only steer the search, so the plain model
is solved. The logical constraint "three alive neighbours imply an alive cell" uses one extra binary per
cell that tells whether the cell has at least four alive neighbours.
"""

import gamspy as gp

N = 6


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(N + 2), description="rows and columns including the dead border")
    j = gp.Alias(m, "j", alias_with=i)
    di = gp.Set(m, "di", records=["-1", "0", "1"])
    dj = gp.Alias(m, "dj", alias_with=di)
    inside = gp.Set(m, "inside", domain=i, records=range(1, N + 1))
    inside2 = gp.Alias(m, "inside2", alias_with=inside)
    half = -(-N // 2)
    first = gp.Set(m, "first", domain=i, records=range(1, half + 1))
    second = gp.Set(m, "second", domain=i, records=range(half + 1, N))  # upstream leaves out the last row
    edge = gp.Set(m, "edge", domain=i, records=[1, N])

    life = gp.Variable(m, "life", type="binary", domain=[i, j])
    many = gp.Variable(m, "many", type="binary", domain=[i, j], description="at least four alive neighbours")
    life.up[i, j].where[~(inside[i] & inside[j])] = 0

    neighbours = gp.Sum(
        gp.Domain(di, dj).where[(di.val != 0) | (dj.val != 0)],
        life[i.lead(di.val), j.lead(dj.val)],
    )
    cell = inside[i] & inside[j]
    two = gp.Equation(m, "two", domain=[i, j])
    two[i, j].where[cell] = 2 * life[i, j] <= neighbours
    three = gp.Equation(m, "three", domain=[i, j])
    three[i, j].where[cell] = 5 * life[i, j] + neighbours <= 8
    birth_low = gp.Equation(m, "birth_low", domain=[i, j], description="a dead cell has at most 2 ...")
    birth_low[i, j].where[cell] = neighbours <= 2 + 6 * many[i, j] + life[i, j]
    birth_high = gp.Equation(m, "birth_high", domain=[i, j], description="... or at least 4 alive neighbours")
    birth_high[i, j].where[cell] = neighbours >= 4 * many[i, j] - 4 * life[i, j]
    columns = gp.Equation(m, "columns", domain=[i, j], description="no three in a row along the border")
    columns[i, j].where[edge[j] & (i.val < N)] = life[i, j] + life[i.lead(1), j] + life[i.lead(2), j] <= 2
    rows = gp.Equation(m, "rows", domain=[i, j])
    rows[i, j].where[edge[i] & (j.val < N)] = life[i, j] + life[i, j.lead(1)] + life[i, j.lead(2)] <= 2
    sym_rows = gp.Equation(m, "sym_rows", description="symmetry breaking")
    sym_rows[...] = gp.Sum((first, inside), life[first, inside]) >= gp.Sum((second, inside), life[second, inside])
    sym_columns = gp.Equation(m, "sym_columns")
    sym_columns[...] = gp.Sum((inside, first), life[inside, first]) >= gp.Sum((inside, second), life[inside, second])

    model = gp.Model(
        m,
        "game_of_life",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum((inside, inside2), life[inside, inside2]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "board": life.pivot().round().astype(int).values.tolist()}


if __name__ == "__main__":
    print(solve())
