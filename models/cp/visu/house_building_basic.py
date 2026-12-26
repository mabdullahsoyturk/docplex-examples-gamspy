"""Building one house: tasks with precedences only (cp/visu/house_building_basic.py).

It is also the first model of cp/jupyter/scheduling_tuto.ipynb.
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


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    duration = gp.Parameter(m, "duration", domain=t, records=list(DURATION.items()))
    start = gp.Variable(m, "start", type="positive", domain=t)
    precedence = gp.Equation(m, "precedence", domain=[t, t2])
    precedence[before[t, t2]] = start[t2] >= start[t] + duration[t]

    model = gp.Model(m, "house", equations=[precedence], problem="LP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    begin = start.toDict()
    return {
        "objective": 0,  # feasibility problem
        "violated_precedences": sum(begin[a] + DURATION[a] > begin[b] + 1e-6 for a, b in PRECEDENCES),
        "start": begin,
    }


if __name__ == "__main__":
    print(solve())
