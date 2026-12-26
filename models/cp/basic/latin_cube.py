"""Latin cube of order 4: every axis-parallel slice is a diagonal Latin square (cp/basic/latin_cube.py)."""

import gamspy as gp

N = 4


def solve():
    m = gp.Container()
    v = gp.Set(m, "v", records=range(N), description="values and coordinates")
    a = gp.Alias(m, "a", alias_with=v)
    b = gp.Alias(m, "b", alias_with=v)
    c = gp.Alias(m, "c", alias_with=v)
    x = gp.Variable(m, "x", type="binary", domain=[a, b, c, v], description="cell (a, b, c) holds value v")
    x.fx["0", "0", c, c] = 1

    cell = gp.Equation(m, "cell", domain=[a, b, c])
    cell[a, b, c] = gp.Sum(v, x[a, b, c, v]) == 1

    along_c = gp.Equation(m, "along_c", domain=[a, b, v])
    along_c[a, b, v] = gp.Sum(c, x[a, b, c, v]) == 1
    along_b = gp.Equation(m, "along_b", domain=[a, c, v])
    along_b[a, c, v] = gp.Sum(b, x[a, b, c, v]) == 1
    along_a = gp.Equation(m, "along_a", domain=[b, c, v])
    along_a[b, c, v] = gp.Sum(a, x[a, b, c, v]) == 1

    # both diagonals of the slices with fixed a, b and c
    diagonal_a = gp.Equation(m, "diagonal_a", domain=[a, v])
    diagonal_a[a, v] = gp.Sum(b, x[a, b, b, v]) == 1
    diagonal_b = gp.Equation(m, "diagonal_b", domain=[b, v])
    diagonal_b[b, v] = gp.Sum(a, x[a, b, a, v]) == 1
    diagonal_c = gp.Equation(m, "diagonal_c", domain=[c, v])
    diagonal_c[c, v] = gp.Sum(a, x[a, a, c, v]) == 1
    anti_a = gp.Equation(m, "anti_a", domain=[a, v])
    anti_a[a, v] = gp.Sum(gp.Domain(b, c).where[b.val + c.val == N - 1], x[a, b, c, v]) == 1
    anti_b = gp.Equation(m, "anti_b", domain=[b, v])
    anti_b[b, v] = gp.Sum(gp.Domain(a, c).where[a.val + c.val == N - 1], x[a, b, c, v]) == 1
    anti_c = gp.Equation(m, "anti_c", domain=[c, v])
    anti_c[c, v] = gp.Sum(gp.Domain(a, b).where[a.val + b.val == N - 1], x[a, b, c, v]) == 1

    model = gp.Model(m, "latin_cube", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=1))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    cube = {(int(q.a), int(q.b), int(q.c)): int(q.v) for q in x.records.itertuples() if q.level > 0.5}
    span = range(N)
    lines = []
    for s in span:
        for axis in range(3):
            face = {(i, j): cube[tuple([i, j][:axis] + [s] + [i, j][axis:])] for i in span for j in span}
            lines += [[face[i, j] for j in span] for i in span] + [[face[i, j] for i in span] for j in span]
            lines += [[face[i, i] for i in span], [face[i, N - 1 - i] for i in span]]
    return {
        "objective": 0,  # feasibility problem
        "valid_lines": sum(len(set(line)) == N for line in lines),
    }


if __name__ == "__main__":
    print(solve())
