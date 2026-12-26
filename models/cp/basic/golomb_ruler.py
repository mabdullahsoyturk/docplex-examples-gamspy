"""Shortest Golomb rulers, and all of order 7 (cp/basic/golomb_ruler.py, golomb_ruler_all_solutions.py).

All-different on the distances becomes an assignment of the mark pairs to distance values. Orders 7
(cp/jupyter/golomb_ruler.ipynb) and 8 are solved. The optimal rulers of order 7 are enumerated with
one no-good cut per ruler found, in a model with one binary per position of the ruler.
"""

import gamspy as gp


def shortest(order):
    m = gp.Container()
    d = gp.Set(m, "d", records=range(1, (order - 1) ** 2 + 1), description="distances")
    k = gp.Set(m, "k", records=[f"m{q}" for q in range(order)], description="marks")
    j = gp.Alias(m, "j", alias_with=k)
    pair = gp.Set(m, "pair", domain=[k, j], description="mark k is left of mark j")
    pair[k, j] = gp.Ord(k) < gp.Ord(j)

    mark = gp.Variable(m, "mark", type="positive", domain=k, description="position of mark k")
    dist = gp.Variable(m, "dist", type="binary", domain=[k, j, d], description="marks k and j are d apart")
    mark.fx["m0"] = 0
    # t consecutive gaps are different, so they add up to at least 1 + ... + t; the same holds outside the pair
    gaps = gp.Ord(j) - gp.Ord(k)
    dist.fx[k, j, d].where[pair[k, j] & (d.val < gaps * (gaps + 1) / 2)] = 0

    one_distance = gp.Equation(m, "one_distance", domain=[k, j])
    one_distance[pair[k, j]] = gp.Sum(d, dist[k, j, d]) == 1
    define = gp.Equation(m, "define", domain=[k, j])
    define[pair[k, j]] = gp.Sum(d, d.val * dist[k, j, d]) == mark[j] - mark[k]
    all_different = gp.Equation(m, "all_different", domain=d)
    all_different[d] = gp.Sum(pair[k, j], dist[k, j, d]) <= 1
    symmetry = gp.Equation(m, "symmetry", description="the first gap is smaller than the last one")
    symmetry[...] = mark["m1"] - mark["m0"] + 1 <= mark[f"m{order - 1}"] - mark[f"m{order - 2}"]

    model = gp.Model(
        m,
        "golomb",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=1 * mark[f"m{order - 1}"],
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return round(model.objective_value)


def optimal_rulers(order, length):
    """All rulers with the given number of marks and length, without their mirror images."""
    m = gp.Container()
    t = gp.Set(m, "t", records=range(length + 1), description="positions")
    j = gp.Alias(m, "j", alias_with=t)
    cut = gp.Set(m, "cut", records=[f"cut{q}" for q in range(100)])
    found = gp.Set(m, "found", domain=cut, description="rulers found")
    ruler = gp.Parameter(m, "ruler", domain=[cut, t])

    y = gp.Variable(m, "y", type="binary", domain=t, description="there is a mark at t")
    both = gp.Variable(m, "both", type="positive", domain=[t, j], description="marks at t and j")
    y.fx["0"] = 1
    y.fx[str(length)] = 1

    marks = gp.Equation(m, "marks")
    marks[...] = gp.Sum(t, y[t]) == order
    link = gp.Equation(m, "link", domain=[t, j])
    link[t, j].where[t.val < j.val] = both[t, j] >= y[t] + y[j] - 1
    once = gp.Equation(m, "once", domain=t, description="every distance occurs at most once")
    once[t].where[t.val > 0] = gp.Sum(j.where[j.val + t.val <= length], both[j, j.lead(t.val)]) <= 1
    symmetry = gp.Equation(m, "symmetry", domain=t, description="mark at t needs an earlier mark after 0 than before L")
    before = gp.Sum(j.where[(j.val >= 1) & (j.val < length - t.val)], y[j])
    symmetry[t].where[(t.val >= length / 2) & (t.val < length)] = y[t] <= before
    no_good = gp.Equation(m, "no_good", domain=cut)
    no_good[found[cut]] = gp.Sum(t, ruler[cut, t] * y[t]) <= order - 1

    model = gp.Model(m, "rulers", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    rulers = []
    for label in cut.toList():
        model.solve(options=gp.Options(threads=1))
        if model.status not in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer):
            break
        positions = [int(q.t) for q in y.records.itertuples() if q.level > 0.5]
        rulers.append(positions)
        found[label] = True
        for p in positions:
            ruler[label, str(p)] = 1
    return sorted(rulers)


def solve():
    order_7 = shortest(7)
    return {"objective": shortest(8), "order_7": order_7, "rulers_7": optimal_rulers(7, order_7)}


if __name__ == "__main__":
    print(solve())
