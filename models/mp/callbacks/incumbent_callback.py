"""Largest set of points in a triangular grid without equilateral triangles (mp/callbacks/incumbent_callback.py).

The incumbent callback of the script and the progress listeners of the notebook only watch the search and are
left out. `solve()` returns the script's model with 9 rows, as in the notebook
(the 11 rows of the script, optimum 22, take several minutes), and the notebook's instance with 5 rows.
"""

import gamspy as gp


def largest_set(rows):
    points = [(i, j) for i in range(1, rows + 1) for j in range(1, i + 1)]
    triangles = [
        ((i + q, j), (i + k, j + q), (i + k - q, j + k - q))
        for i in range(1, rows)
        for j in range(1, i + 1)
        for k in range(1, rows - i + 1)
        for q in range(k)
    ]
    m = gp.Container()
    p = gp.Set(m, "p", records=[f"p{i}_{j}" for i, j in points], description="grid points")
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(len(triangles))], description="equilateral triangles")
    corner = gp.Set(
        m, "corner", domain=[t, p], records=[(f"t{n}", f"p{i}_{j}") for n, tri in enumerate(triangles) for i, j in tri]
    )
    a = gp.Variable(m, "a", type="binary", domain=p)
    not_all = gp.Equation(m, "not_all", domain=t)
    not_all[t] = gp.Sum(corner[t, p], a[p]) <= 2
    model = gp.Model(m, "love_hearts", equations=[not_all], problem="MIP", sense="max", objective=gp.Sum(p, a[p]))
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.999, threads=4))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return model.objective_value


def solve():
    return {"objective": largest_set(9), "rows_5": largest_set(5)}


if __name__ == "__main__":
    print(solve())
