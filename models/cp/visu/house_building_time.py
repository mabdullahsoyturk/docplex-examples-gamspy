"""Building one house with earliness and tardiness costs (cp/visu/house_building_time.py).

The segmented cost functions of the CP model are convex, so the model is an LP. The second model of
cp/jupyter/scheduling_tuto.ipynb is the same.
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
RELEASE = {"masonry": (25, 200), "carpentry": (75, 300), "ceiling": (75, 100)}  # date, cost per day too early
DUE = {"moving": (100, 400)}  # date, cost per day too late


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    duration = gp.Parameter(m, "duration", domain=t, records=list(DURATION.items()))
    release = gp.Parameter(m, "release", domain=t, records=[(k, d) for k, (d, _) in RELEASE.items()])
    early_cost = gp.Parameter(m, "early_cost", domain=t, records=[(k, c) for k, (_, c) in RELEASE.items()])
    due = gp.Parameter(m, "due", domain=t, records=[(k, d) for k, (d, _) in DUE.items()])
    late_cost = gp.Parameter(m, "late_cost", domain=t, records=[(k, c) for k, (_, c) in DUE.items()])

    start = gp.Variable(m, "start", type="positive", domain=t)
    early = gp.Variable(m, "early", type="positive", domain=t, description="days started too early")
    late = gp.Variable(m, "late", type="positive", domain=t, description="days finished too late")
    precedence = gp.Equation(m, "precedence", domain=[t, t2])
    precedence[before[t, t2]] = start[t2] >= start[t] + duration[t]
    earliness = gp.Equation(m, "earliness", domain=t)
    earliness[t].where[early_cost[t]] = early[t] >= release[t] - start[t]
    tardiness = gp.Equation(m, "tardiness", domain=t)
    tardiness[t].where[late_cost[t]] = late[t] >= start[t] + duration[t] - due[t]

    model = gp.Model(
        m,
        "house",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum(t, early_cost[t] * early[t] + late_cost[t] * late[t]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
