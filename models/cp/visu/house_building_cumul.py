"""Five houses with three workers and five payments (cp/visu/house_building_cumul.py).

Cumulative functions become a time-indexed model. All data are multiples of five days, so periods of five days are
exact. The houses are identical (the script passes release dates but does not use them), so the model only
counts how many houses have a task started in a period: the k-th start of every task belongs to the k-th house.
"""

import gamspy as gp

DURATION = {
    "masonry": 35,
    "carpentry": 15,
    "plumbing": 40,
    "ceiling": 15,
    "roofing": 5,
    "painting": 10,
    "windows": 5,
    "facade": 10,
    "garden": 5,
    "moving": 5,
}
PRECEDENCES = [
    ("masonry", "carpentry"),
    ("masonry", "plumbing"),
    ("masonry", "ceiling"),
    ("carpentry", "roofing"),
    ("ceiling", "painting"),
    ("roofing", "windows"),
    ("roofing", "facade"),
    ("plumbing", "facade"),
    ("roofing", "garden"),
    ("plumbing", "garden"),
    ("windows", "moving"),
    ("facade", "moving"),
    ("garden", "moving"),
    ("painting", "moving"),
]
HOUSES = 5
WORKERS = 3
PAYMENT, PAYMENT_INTERVAL = 30000, 60
DAY_COST = 200
STEP = 5
HORIZON = 330


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=range(0, HORIZON // STEP + 1), description="periods of five days")
    q = gp.Alias(m, "q", alias_with=p)
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    length = gp.Parameter(m, "length", domain=t, records=[(k, d // STEP) for k, d in DURATION.items()])
    paid = gp.Parameter(m, "paid", domain=p, description="money received up to the start of period p")
    paid[p] = PAYMENT * gp.math.Min(HOUSES, 1 + gp.math.floor(p.val * STEP / PAYMENT_INTERVAL))

    start = gp.Variable(m, "start", type="integer", domain=[t, p], description="houses whose task t starts in p")
    running = gp.Variable(m, "running", type="binary", domain=p, description="work is still going on in period p")
    start.up[t, p] = WORKERS
    start.fx[t, p].where[p.val + length[t] > gp.Card(p)] = 0

    all_houses = gp.Equation(m, "all_houses", domain=t)
    all_houses[t] = gp.Sum(p, start[t, p]) == HOUSES
    precedence = gp.Equation(m, "precedence", domain=[t, t2, p])
    precedence[before[t, t2], p] = gp.Sum(q.where[q.val <= p.val], start[t2, q]) <= gp.Sum(
        q.where[q.val + length[t] <= p.val], start[t, q]
    )
    workers = gp.Equation(m, "workers", domain=p)
    workers[p] = (
        gp.Sum(gp.Domain(t, q).where[(q.val <= p.val) & (q.val + length[t] > p.val)], start[t, q])
        <= WORKERS * running[p]
    )
    cash = gp.Equation(m, "cash", domain=p, description="tasks are paid when they start")
    cash[p] = gp.Sum((t, q), (DAY_COST * STEP * length[t] * start[t, q]).where[q.val <= p.val]) <= paid[p]
    no_gap = gp.Equation(m, "no_gap", domain=p)
    no_gap[p].where[gp.Ord(p) > 1] = running[p] <= running[p.lag(1)]

    model = gp.Model(
        m,
        "houses",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(p, STEP * running[p]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=4.9, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
