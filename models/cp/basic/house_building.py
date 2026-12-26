"""Building five houses with skilled workers (cp/basic/house_building.py).

Optional intervals with alternative, no_overlap and presence constraints become assignment binaries and
disjunctive big-M constraints. The due date is loose here; the version with a tight deadline
is models/cp/visu/house_building_optional.py.
"""

import gamspy as gp

HOUSES = 5
MAX_AMOUNT_OF_WORK = 200000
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

SKILLS = {
    ("Joe", "masonry"): 9,
    ("Joe", "carpentry"): 7,
    ("Joe", "ceiling"): 5,
    ("Joe", "roofing"): 6,
    ("Joe", "windows"): 8,
    ("Joe", "facade"): 5,
    ("Joe", "garden"): 5,
    ("Joe", "moving"): 6,
    ("Jack", "masonry"): 5,
    ("Jack", "plumbing"): 7,
    ("Jack", "ceiling"): 8,
    ("Jack", "roofing"): 7,
    ("Jack", "painting"): 9,
    ("Jack", "facade"): 5,
    ("Jack", "garden"): 5,
    ("Jim", "carpentry"): 5,
    ("Jim", "painting"): 6,
    ("Jim", "windows"): 5,
    ("Jim", "garden"): 9,
    ("Jim", "moving"): 8,
}
CONTINUITIES = [
    ("Joe", "masonry", "carpentry"),
    ("Jack", "roofing", "facade"),
    ("Joe", "carpentry", "roofing"),
    ("Jim", "garden", "moving"),
]


def solve():
    m = gp.Container()
    h = gp.Set(m, "h", records=[f"h{k}" for k in range(1, HOUSES + 1)], description="houses")
    h2 = gp.Alias(m, "h2", alias_with=h)
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    w = gp.Set(m, "w", records=["Joe", "Jack", "Jim"], description="workers")
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(len(CONTINUITIES))], description="continuity rules")
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    rule = gp.Set(m, "rule", domain=[c, w, t, t2], records=[(f"c{k}", *q) for k, q in enumerate(CONTINUITIES)])
    duration = gp.Parameter(m, "duration", domain=t, records=list(DURATION.items()))
    skill = gp.Parameter(m, "skill", domain=[w, t], records=[(*key, level) for key, level in SKILLS.items()])

    does = gp.Variable(m, "does", type="binary", domain=[h, t, w], description="worker w does task t of house h")
    start = gp.Variable(m, "start", type="positive", domain=[h, t])
    first = gp.Variable(m, "first", type="binary", domain=[h, t, h2, t2], description="(h,t) before (h2,t2)")
    does.fx[h, t, w].where[skill[w, t] == 0] = 0
    start.up[h, t] = MAX_AMOUNT_OF_WORK - duration[t]
    big_m = HOUSES * sum(DURATION.values())  # no schedule needs more time than doing all tasks one by one

    alternative = gp.Equation(m, "alternative", domain=[h, t])
    alternative[h, t] = gp.Sum(w, does[h, t, w]) == 1
    precedence = gp.Equation(m, "precedence", domain=[h, t, t2])
    precedence[h, before[t, t2]] = start[h, t2] >= start[h, t] + duration[t]
    continuity = gp.Equation(m, "continuity", domain=[h, c])
    continuity[h, c] = gp.Sum(rule[c, w, t, t2], does[h, t, w]) == gp.Sum(rule[c, w, t, t2], does[h, t2, w])
    pair = gp.Set(m, "pair", domain=[h, t, h2, t2], description="unordered pairs of tasks")
    pair[h, t, h2, t2] = (gp.Ord(h) < gp.Ord(h2)) | ((gp.Ord(h) == gp.Ord(h2)) & (gp.Ord(t) < gp.Ord(t2)))
    both = 2 - does[h, t, w] - does[h2, t2, w]
    shared = pair[h, t, h2, t2] & (skill[w, t] > 0) & (skill[w, t2] > 0)
    no_overlap = gp.Equation(m, "no_overlap", domain=[h, t, h2, t2, w])
    no_overlap[h, t, h2, t2, w].where[shared] = start[h2, t2] >= start[h, t] + duration[t] - big_m * (
        1 - first[h, t, h2, t2] + both
    )
    no_overlap2 = gp.Equation(m, "no_overlap2", domain=[h, t, h2, t2, w])
    no_overlap2[h, t, h2, t2, w].where[shared] = start[h, t] >= start[h2, t2] + duration[t2] - big_m * (
        first[h, t, h2, t2] + both
    )

    model = gp.Model(
        m,
        "house_building",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum((h, t, w), skill[w, t] * does[h, t, w]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
