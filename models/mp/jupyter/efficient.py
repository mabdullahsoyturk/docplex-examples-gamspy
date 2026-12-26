"""Covering model used as a benchmark for model building (mp/jupyter/efficient.ipynb).

The notebook only times how fast docplex builds this model and never solves it. The model is the last
variant (`build_bench_model7`): minimise sum (k+1) y_k with sum_j (i + (i+j) mod 3) y_j >= i for every i and
at least two selected variables.
"""

import gamspy as gp

SIZE = 100


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"n{k}" for k in range(SIZE)])
    j = gp.Alias(m, "j", alias_with=i)
    y = gp.Variable(m, "y", type="binary", domain=i)
    row, col = gp.Ord(i) - 1, gp.Ord(j) - 1
    cover = gp.Equation(m, "cover", domain=i)
    cover[i] = gp.Sum(j, (row + gp.math.mod(row + col, 3)) * y[j]) >= row
    at_least_two = gp.Equation(m, "at_least_two")
    at_least_two[...] = gp.Sum(j, y[j]) >= 2
    model = gp.Model(
        m, "bench", equations=[cover, at_least_two], problem="MIP", sense="min", objective=gp.Sum(j, gp.Ord(j) * y[j])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
