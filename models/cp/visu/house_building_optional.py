"""Houses with skilled workers and a deadline (cp/visu/house_building_optional.py).

Also cp/jupyter/house_building.ipynb and the fifth model of cp/jupyter/scheduling_tuto.ipynb. Optional intervals and
no_overlap become a time-indexed model. All durations are multiples of five days, so periods of five days are exact.
The houses are identical: the k-th start of every task belongs to the k-th house.
"""

import gamspy as gp

HOUSES = 5
DEADLINE = 318
STEP = 5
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
SKILL = {  # Joe, Jack, Jim; 0: cannot do it
    "masonry": (9, 5, 0),
    "carpentry": (7, 0, 5),
    "plumbing": (0, 7, 0),
    "ceiling": (5, 8, 0),
    "roofing": (6, 7, 0),
    "painting": (0, 9, 6),
    "windows": (8, 0, 5),
    "facade": (5, 5, 0),
    "garden": (5, 5, 9),
    "moving": (6, 0, 8),
}


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=range(DEADLINE // STEP), description="periods of five days")
    q = gp.Alias(m, "q", alias_with=p)
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    w = gp.Set(m, "w", records=["Joe", "Jack", "Jim"], description="workers")
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    length = gp.Parameter(m, "length", domain=t, records=[(k, d // STEP) for k, d in DURATION.items()])
    skill = gp.Parameter(
        m, "skill", domain=[t, w], records=[(k, n, v) for k, q_ in SKILL.items() for n, v in zip(w.toList(), q_)]
    )

    start = gp.Variable(m, "start", type="binary", domain=[t, w, p], description="w starts task t of some house in p")
    start.fx[t, w, p].where[(skill[t, w] == 0) | (p.val + length[t] > gp.Card(p))] = 0
    all_houses = gp.Equation(m, "all_houses", domain=t)
    all_houses[t] = gp.Sum((w, p), start[t, w, p]) == HOUSES
    precedence = gp.Equation(m, "precedence", domain=[t, t2, p])
    precedence[before[t, t2], p] = gp.Sum(gp.Domain(w, q).where[q.val <= p.val], start[t2, w, q]) <= gp.Sum(
        gp.Domain(w, q).where[q.val + length[t] <= p.val], start[t, w, q]
    )
    one_task = gp.Equation(m, "one_task", domain=[w, p], description="a worker does one task at a time")
    one_task[w, p] = gp.Sum(gp.Domain(t, q).where[(q.val <= p.val) & (q.val + length[t] > p.val)], start[t, w, q]) <= 1

    model = gp.Model(
        m,
        "houses",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum((t, w, p), skill[t, w] * start[t, w, p]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
