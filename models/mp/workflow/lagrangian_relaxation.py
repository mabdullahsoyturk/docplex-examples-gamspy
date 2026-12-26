"""Generalized assignment problem and its Lagrangian relaxation (mp/workflow/lagrangian_relaxation.py).

The loop relaxes "each task at most once": the slack p of a task is rewarded by a multiplier, and
multipliers are reduced by p / iteration until no slack is rewarded. The number of iterations depends on
which of several optimal solutions the solver returns, so only the final value is compared.
"""

import gamspy as gp

B = [15, 15, 15]
C = [[6, 10, 1], [12, 12, 5], [15, 4, 3], [10, 3, 9], [8, 9, 5]]
A = [[5, 7, 2], [14, 8, 7], [10, 6, 12], [8, 4, 15], [6, 12, 5]]
MAX_ITERATIONS = 101


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{k}" for k in range(len(C))])
    j = gp.Set(m, "j", records=[f"j{k}" for k in range(len(B))])
    a = gp.Parameter(
        m, "a", domain=[i, j], records=[(f"i{r}", f"j{c}", v) for r, row in enumerate(A) for c, v in enumerate(row)]
    )
    b = gp.Parameter(m, "b", domain=j, records=[(f"j{c}", v) for c, v in enumerate(B)])
    c = gp.Parameter(
        m, "c", domain=[i, j], records=[(f"i{r}", f"j{k}", v) for r, row in enumerate(C) for k, v in enumerate(row)]
    )
    multiplier = gp.Parameter(m, "multiplier", domain=i)

    x = gp.Variable(m, "x", type="binary", domain=[i, j])
    p = gp.Variable(m, "p", type="positive", domain=i, description="slack of the assignment constraint")
    profit = gp.Sum((i, j), c[i, j] * x[i, j])

    resource = gp.Equation(m, "resource", domain=j)
    resource[j] = gp.Sum(i, a[i, j] * x[i, j]) <= b[j]
    at_most_one = gp.Equation(m, "at_most_one", domain=i)
    at_most_one[i] = gp.Sum(j, x[i, j]) <= 1
    with_slack = gp.Equation(m, "with_slack", domain=i)
    with_slack[i] = gp.Sum(j, x[i, j]) == 1 - p[i]

    exact = gp.Options(relative_optimality_gap=0, threads=1)
    gap = gp.Model(m, "gap", equations=[resource, at_most_one], problem="MIP", sense="max", objective=profit)
    gap.solve(options=exact)
    assert gap.status == gp.ModelStatus.OptimalGlobal

    relaxed = gp.Model(
        m,
        "relaxed",
        equations=[resource, with_slack],
        problem="MIP",
        sense="max",
        objective=profit + gp.Sum(i, multiplier[i] * p[i]),
    )
    multiplier[i] = 1
    for iteration in range(1, MAX_ITERATIONS + 1):
        relaxed.solve(options=exact)
        assert relaxed.status == gp.ModelStatus.OptimalGlobal
        reward = gp.Smax(i, multiplier[i] * p.l[i]).toValue()
        if reward < 1e-6:
            break
        multiplier[i] = gp.math.Max(multiplier[i] - p.l[i] / iteration, 0)
    return {
        "objective": gap.objective_value,
        "lagrangian_objective": relaxed.objective_value,
        "converged": bool(reward < 1e-6),
        "iterations": iteration,
    }


if __name__ == "__main__":
    print(solve())
