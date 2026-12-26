"""Eight queens (cp/basic/n_queen.py, cp/jupyter/n_queen.ipynb)."""

import gamspy as gp

N = 8


def solve():
    m = gp.Container()
    r = gp.Set(m, "r", records=range(1, N + 1), description="rows")
    c = gp.Set(m, "c", records=range(1, N + 1), description="columns")
    plus = gp.Set(m, "plus", records=range(2, 2 * N + 1), description="diagonals r + c")
    minus = gp.Set(m, "minus", records=range(-N + 1, N), description="diagonals r - c")
    x = gp.Variable(m, "x", type="binary", domain=[r, c], description="queen on (r, c)")

    row = gp.Equation(m, "row", domain=r)
    row[r] = gp.Sum(c, x[r, c]) == 1
    column = gp.Equation(m, "column", domain=c)
    column[c] = gp.Sum(r, x[r, c]) == 1
    up = gp.Equation(m, "up", domain=plus)
    up[plus] = gp.Sum(gp.Domain(r, c).where[r.val + c.val == plus.val], x[r, c]) <= 1
    down = gp.Equation(m, "down", domain=minus)
    down[minus] = gp.Sum(gp.Domain(r, c).where[r.val - c.val == minus.val], x[r, c]) <= 1

    model = gp.Model(m, "queens", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=1))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    queens = [(int(q.r), int(q.c)) for q in x.records.itertuples() if q.level > 0.5]
    return {
        "objective": 0,  # feasibility problem
        "queens": len(queens),
        "attacks": sum(
            a == c or b == d or abs(a - c) == abs(b - d) for k, (a, b) in enumerate(queens) for c, d in queens[k + 1 :]
        ),
        "columns": [c for _, c in sorted(queens)],
    }


if __name__ == "__main__":
    print(solve())
