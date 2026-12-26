"""Latin square of order 16 with different values on both diagonals (cp/basic/latin_square.py)."""

import gamspy as gp

N = 16


def solve():
    m = gp.Container()
    v = gp.Set(m, "v", records=range(N), description="values, rows and columns")
    r = gp.Alias(m, "r", alias_with=v)
    c = gp.Alias(m, "c", alias_with=v)
    x = gp.Variable(m, "x", type="binary", domain=[r, c, v], description="cell (r, c) holds value v")
    x.fx["0", c, c] = 1

    cell = gp.Equation(m, "cell", domain=[r, c])
    cell[r, c] = gp.Sum(v, x[r, c, v]) == 1
    row = gp.Equation(m, "row", domain=[r, v])
    row[r, v] = gp.Sum(c, x[r, c, v]) == 1
    column = gp.Equation(m, "column", domain=[c, v])
    column[c, v] = gp.Sum(r, x[r, c, v]) == 1
    diagonal = gp.Equation(m, "diagonal", domain=v)
    diagonal[v] = gp.Sum(r, x[r, r, v]) == 1
    anti_diagonal = gp.Equation(m, "anti_diagonal", domain=v)
    anti_diagonal[v] = gp.Sum(gp.Domain(r, c).where[r.val + c.val == N - 1], x[r, c, v]) == 1

    model = gp.Model(m, "latin_square", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=1))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    grid = {(int(q.r), int(q.c)): int(q.v) for q in x.records.itertuples() if q.level > 0.5}
    span = range(N)
    lines = [[(i, j) for j in span] for i in span] + [[(i, j) for i in span] for j in span]
    lines += [[(i, i) for i in span], [(i, N - 1 - i) for i in span]]
    return {
        "objective": 0,  # feasibility problem
        "valid_lines": sum(len({grid[q] for q in line}) == N for line in lines),
        "grid": [[grid[i, j] for j in span] for i in span],
    }


if __name__ == "__main__":
    print(solve())
