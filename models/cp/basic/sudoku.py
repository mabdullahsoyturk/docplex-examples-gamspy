"""Sudoku (cp/basic/sudoku.py, cp/jupyter/sudoku.ipynb)."""

import gamspy as gp

PROBLEMS = {
    "script": [
        "070000049",
        "000400000",
        "403507008",
        "007250400",
        "000000800",
        "004030592",
        "618000005",
        "090100030",
        "005000007",
    ],
    "notebook": [
        "000006000",
        "059000008",
        "200008000",
        "045000000",
        "003000000",
        "006003054",
        "000325006",
        "000000000",
        "000000000",
    ],
}


def solve_grid(clues):
    m = gp.Container()
    v = gp.Set(m, "v", records=range(1, 10), description="digits, rows and columns")
    r = gp.Alias(m, "r", alias_with=v)
    c = gp.Alias(m, "c", alias_with=v)
    b = gp.Set(m, "b", records=[f"b{k}" for k in range(9)], description="3 x 3 blocks")
    in_block = gp.Set(
        m,
        "in_block",
        domain=[b, r, c],
        records=[(f"b{i // 3 * 3 + j // 3}", i + 1, j + 1) for i in range(9) for j in range(9)],
    )
    given = gp.Set(
        m,
        "given",
        domain=[r, c, v],
        records=[(i + 1, j + 1, d) for i, row in enumerate(clues) for j, d in enumerate(row) if d != "0"],
    )
    x = gp.Variable(m, "x", type="binary", domain=[r, c, v], description="cell (r, c) holds digit v")
    x.fx[r, c, v].where[given[r, c, v]] = 1

    cell = gp.Equation(m, "cell", domain=[r, c])
    cell[r, c] = gp.Sum(v, x[r, c, v]) == 1
    row = gp.Equation(m, "row", domain=[r, v])
    row[r, v] = gp.Sum(c, x[r, c, v]) == 1
    column = gp.Equation(m, "column", domain=[c, v])
    column[c, v] = gp.Sum(r, x[r, c, v]) == 1
    block = gp.Equation(m, "block", domain=[b, v])
    block[b, v] = gp.Sum(in_block[b, r, c], x[r, c, v]) == 1

    model = gp.Model(m, "sudoku", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=1))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    digit = {(int(q.r), int(q.c)): q.v for q in x.records.itertuples() if q.level > 0.5}
    return ["".join(digit[i, j] for j in range(1, 10)) for i in range(1, 10)]


def solve():
    return {"objective": 0, "grids": {name: solve_grid(clues) for name, clues in PROBLEMS.items()}}


if __name__ == "__main__":
    print(solve())
