"""Smallest increasing integer sequence as an LP (mp/jupyter/sktrans/transformers.ipynb).

The notebook passes this LP to a scikit-learn style transformer as a sparse matrix.
"""

import gamspy as gp

N = 11


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, N + 1))
    x = gp.Variable(m, "x", type="positive", domain=i)
    x.lo[i], x.up[i] = 1, 2 * N
    increase = gp.Equation(m, "increase", domain=i)
    increase[i].where[~i.last] = x[i.lead(1)] >= x[i] + 1
    model = gp.Model(
        m,
        "sequence",
        equations=[increase],
        problem="LP",
        sense="min",
        objective=gp.Sum(i.where[i.first | i.last], x[i]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "values": [v for _, v in x.toList()]}


if __name__ == "__main__":
    print(solve())
