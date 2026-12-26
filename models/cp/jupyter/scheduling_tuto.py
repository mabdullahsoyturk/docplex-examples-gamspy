"""Houses at different sites: travel times, weighted tardiness and house length (cp/jupyter/scheduling_tuto.ipynb).

Third chapter of the tutorial (mdl2). The other chapters are the models house_building_basic, _time, _calendar, _cumul,
_optional and _state in models/cp/visu. no_overlap with a transition matrix becomes order binaries with big-M
constraints. The first four of five houses are used, so that the MIP proves optimality.
"""

import gamspy as gp

HOUSES = 4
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
WORKER = {
    "masonry": "Joe",
    "carpentry": "Joe",
    "plumbing": "Jim",
    "ceiling": "Jim",
    "roofing": "Joe",
    "painting": "Jim",
    "windows": "Jim",
    "facade": "Joe",
    "garden": "Joe",
    "moving": "Jim",
}
RELEASE = [0, 0, 151, 59, 243]
DUE = [120, 212, 304, 181, 425]
WEIGHT = [100, 100, 100, 200, 100]
PUBLISHED = 17065  # cost in the saved output of the notebook, an upper bound for the optimum


def longest_paths():
    """Shortest time from the start of a house to a task, and from the start of a task to the end of the house."""
    head, tail = dict.fromkeys(DURATION, 0), dict(DURATION)
    for _ in DURATION:
        for a, b in PRECEDENCES:
            head[b] = max(head[b], head[a] + DURATION[a])
            tail[a] = max(tail[a], DURATION[a] + tail[b])
    return head, tail


def solve(n_houses=HOUSES):
    head, tail = longest_paths()
    labels = [f"h{k}" for k in range(n_houses)]
    m = gp.Container()
    h = gp.Set(m, "h", records=labels, description="houses")
    h2 = gp.Alias(m, "h2", alias_with=h)
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    same_worker = gp.Set(
        m, "same_worker", domain=[t, t2], records=[(a, b) for a in WORKER for b in WORKER if WORKER[a] == WORKER[b]]
    )
    duration = gp.Parameter(m, "duration", domain=t, records=list(DURATION.items()))
    release = gp.Parameter(m, "release", domain=h, records=list(zip(labels, RELEASE)))
    due = gp.Parameter(m, "due", domain=h, records=list(zip(labels, DUE)))
    weight = gp.Parameter(m, "weight", domain=h, records=list(zip(labels, WEIGHT)))
    latest = gp.Parameter(m, "latest", domain=h, description="end of the house if the cost is not above PUBLISHED")
    latest[h] = due[h] + gp.math.floor(PUBLISHED / weight[h])
    from_start = gp.Parameter(m, "from_start", domain=t, records=list(head.items()))
    to_end = gp.Parameter(m, "to_end", domain=t, records=list(tail.items()))

    start = gp.Variable(m, "start", type="positive", domain=[h, t])
    first = gp.Variable(m, "first", type="binary", domain=[h, t, h2, t2], description="(h,t) before (h2,t2)")
    begin = gp.Variable(m, "begin", type="positive", domain=h, description="start of the house")
    end = gp.Variable(m, "end", type="positive", domain=h, description="end of the house")
    tardiness = gp.Variable(m, "tardiness", type="positive", domain=h)
    start.lo[h, t] = release[h] + from_start[t]
    start.up[h, t] = latest[h] - to_end[t]

    precedence = gp.Equation(m, "precedence", domain=[h, t, t2])
    precedence[h, before[t, t2]] = start[h, t2] >= start[h, t] + duration[t]
    span_begin = gp.Equation(m, "span_begin", domain=[h, t])
    span_begin[h, t] = begin[h] <= start[h, t] - from_start[t]
    span_end = gp.Equation(m, "span_end", domain=[h, t])
    span_end[h, t] = end[h] >= start[h, t] + to_end[t]
    late = gp.Equation(m, "late", domain=h)
    late[h] = tardiness[h] >= end[h] - due[h]

    closure = set(PRECEDENCES)
    for _ in DURATION:
        closure |= {(a, d) for a, b in closure for c, d in closure if b == c}
    after = gp.Set(m, "after", domain=[t, t2], records=sorted(closure), description="t2 comes after t in a house")
    pair = gp.Set(m, "pair", domain=[h, t, h2, t2], description="unordered pairs of tasks of one worker")
    pair[h, t, h2, t2] = same_worker[t, t2] & (
        (gp.Ord(h) < gp.Ord(h2)) | ((gp.Ord(h) == gp.Ord(h2)) & (gp.Ord(t) < gp.Ord(t2)))
    )
    pair[h, t, h, t2].where[after[t, t2] | after[t2, t]] = False
    travel = gp.math.abs(gp.Ord(h) - gp.Ord(h2))
    big_1 = latest[h] - to_end[t] + duration[t] + travel - release[h2] - from_start[t2]
    big_2 = latest[h2] - to_end[t2] + duration[t2] + travel - release[h] - from_start[t]
    order_1 = gp.Equation(m, "order_1", domain=[h, t, h2, t2])
    order_1[pair[h, t, h2, t2]] = start[h2, t2] >= start[h, t] + duration[t] + travel - big_1 * (
        1 - first[h, t, h2, t2]
    )
    order_2 = gp.Equation(m, "order_2", domain=[h, t, h2, t2])
    order_2[pair[h, t, h2, t2]] = start[h, t] >= start[h2, t2] + duration[t2] + travel - big_2 * first[h, t, h2, t2]

    model = gp.Model(
        m,
        "houses",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(h, weight[h] * tardiness[h] + end[h] - begin[h]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
