"""Nine small models with logical constraints (mp/jupyter/logical_cts.ipynb).

docplex uses the truth value of a constraint as a binary expression. Here each truth value is a binary variable:
for an integer x in [0, U], `equals` splits the range into x < k, x = k and x > k; inequalities, indicators and
if-then constraints use big-M terms derived from the variable bounds.
"""

import gamspy as gp


def equals(m, x, value, upper):
    """Return a binary that is 1 exactly when the integer variable x (0 <= x <= upper) equals value."""
    is_equal = gp.Variable(m, f"{x.name}_eq_{value}", type="binary", domain=x.domain)
    above = gp.Variable(m, f"{x.name}_gt_{value}", type="binary", domain=x.domain)
    below = 1 - is_equal[...] - above[...]
    one = gp.Equation(m, f"{x.name}_one_{value}", domain=x.domain)
    one[...] = is_equal[...] + above[...] <= 1
    high = gp.Equation(m, f"{x.name}_high_{value}", domain=x.domain)
    high[...] = x[...] <= (value - 1) * below + value * is_equal[...] + upper * above[...]
    low = gp.Equation(m, f"{x.name}_low_{value}", domain=x.domain)
    low[...] = x[...] >= value * is_equal[...] + (value + 1) * above[...]
    return is_equal


def integer(m, name, upper):
    x = gp.Variable(m, name, type="integer")
    x.up[...] = upper
    return x


def maximise(m, name, objective):
    model = gp.Model(m, name, equations=m.getEquations(), problem="MIP", sense="max", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    result = {}

    # 1: the constraint is posted; 2: only its truth value is used, so it does not restrict x and y
    for name, posted in (("posted", True), ("not_posted", False)):
        m = gp.Container()
        x, y = integer(m, "x", 4), integer(m, "y", 4)
        truth = gp.Variable(m, "truth", type="binary", description="truth value of x + y <= 3")
        if posted:
            truth.lo[...] = 1
        upper = gp.Equation(m, "upper")
        upper[...] = x + y <= 3 + 5 * (1 - truth)
        lower = gp.Equation(m, "lower")
        lower[...] = x + y >= 4 * (1 - truth)
        result[name] = maximise(m, name, x + y)

    # 3: y = 4 implies x = 2
    m = gp.Container()
    x, y = integer(m, "x", 4), integer(m, "y", 4)
    implies = gp.Equation(m, "implies")
    implies[...] = equals(m, y, 4, 4) <= equals(m, x, 2, 4)
    result["implication"] = maximise(m, "logical3", 1 * y)

    # 3b: x = 3, or y = z = 5
    m = gp.Container()
    x, y, z = integer(m, "x", 4), integer(m, "y", 10), integer(m, "z", 10)
    either = gp.Equation(m, "either")
    either[...] = 2 * equals(m, x, 3, 4) + equals(m, y, 5, 10) + equals(m, z, 5, 10) == 2
    x.up[...] = 2
    result["either_or"] = maximise(m, "logical31", x + y + z)

    # 4: exactly one of ten variables equals 3; then prefer the first ones
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 11))
    xs = gp.Variable(m, "xs", type="integer", domain=i)
    xs.up[i] = 100
    is_three = equals(m, xs, 3, 100)
    exactly_one = gp.Equation(m, "exactly_one")
    exactly_one[...] = gp.Sum(i, is_three[i]) == 1
    result["exactly_one"] = maximise(m, "logical4", gp.Sum(i, xs[i]))
    result["with_preference"] = maximise(m, "logical4b", gp.Sum(i, xs[i] - gp.Ord(i) * is_three[i]))

    # 5: negation of x + y >= 7
    m = gp.Container()
    x, y = integer(m, "x", 4), integer(m, "y", 4)
    truth = gp.Variable(m, "truth", type="binary", description="truth value of x + y >= 7")
    truth.up[...] = 0
    upper = gp.Equation(m, "upper")
    upper[...] = x + y <= 6 + 2 * truth
    lower = gp.Equation(m, "lower")
    lower[...] = x + y >= 7 * truth
    result["negation"] = maximise(m, "logical5", x + y)
    truth.up[...] = 1
    result["without_negation"] = maximise(m, "logical5b", x + y)

    # 6: x != 3 and y != 4
    m = gp.Container()
    x, y = integer(m, "x", 4), integer(m, "y", 4)
    equals(m, x, 3, 4).up[...] = 0
    equals(m, y, 4, 4).up[...] = 0
    order = gp.Equation(m, "order")
    order[...] = x + 1 <= y
    total = gp.Equation(m, "total")
    total[...] = x + y <= 7
    result["not_equal"] = maximise(m, "logical6", x + y)

    # 7: b is equivalent to i = 5 and to j = 7
    m = gp.Container()
    k = gp.Set(m, "k", records=range(1, 8))
    ks, js = (gp.Variable(m, name, type="integer", domain=k) for name in ("ks", "js"))
    ks.up[k] = 10
    js.up[k] = 10
    b, b2 = equals(m, ks, 5, 10), equals(m, js, 7, 10)
    same = gp.Equation(m, "same", domain=k)
    same[k] = b[k] == b2[k]
    result["equivalence"] = maximise(m, "logical7", gp.Sum(k, b[k]))

    # 8: without and with the indicator b = 1 -> x <= 3.14
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    x.up[...] = 100
    b = gp.Variable(m, "b", type="binary")
    switch = gp.Parameter(m, "switch", records=0)
    indicator = gp.Equation(m, "indicator")
    indicator[...] = x <= 100 - (100 - 3.14) * switch * b
    result["free"] = maximise(m, "logical8", 100 * b + x)
    switch[...] = 1
    result["indicator"] = maximise(m, "logical8b", 100 * b + x)

    # 9: if y + z >= 10 then x <= 3.14, with two objectives
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    x.up[...] = 100
    y, z = integer(m, "y", 11), integer(m, "z", 13)
    large = gp.Variable(m, "large", type="binary", description="y + z >= 10")
    if_part = gp.Equation(m, "if_part")
    if_part[...] = y + z <= 9 + 15 * large
    then_part = gp.Equation(m, "then_part")
    then_part[...] = x <= 100 - (100 - 3.14) * large
    result["if_then_100"] = maximise(m, "logical9", x + 100 * (y + z))
    result["if_then_2"] = maximise(m, "logical9b", x + 2 * (y + z))
    result["objective"] = result["if_then_2"]
    return result


if __name__ == "__main__":
    print(solve())
