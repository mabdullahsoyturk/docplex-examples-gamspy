"""Houses with clean and dirty tasks and two workers (cp/visu/house_building_state.py).

A state function tells whether a house is clean or dirty, and going from dirty to clean takes one day. The time-indexed
model has a binary for the state of every house on every day. Upstream builds five houses; CP Optimizer does not
prove its result, so the first two houses are used here.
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
CLEAN = ["plumbing", "ceiling", "painting"]
DIRTY = ["masonry", "carpentry", "roofing", "windows"]
WORKERS = 2
CLEANING_TIME = 1
RELEASE = [31, 0, 90, 120, 90]


def solve(n_houses=2, horizon=170):
    m = gp.Container()
    p = gp.Set(m, "p", records=range(horizon), description="days")
    h = gp.Set(m, "h", records=[f"h{k}" for k in range(n_houses)], description="houses")
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    clean = gp.Set(m, "clean", domain=t, records=CLEAN)
    dirty = gp.Set(m, "dirty", domain=t, records=DIRTY)
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    duration = gp.Parameter(m, "duration", domain=t, records=list(DURATION.items()))
    release = gp.Parameter(m, "release", domain=h, records=[(f"h{k}", RELEASE[k]) for k in range(n_houses)])

    begun = gp.Variable(m, "begun", type="binary", domain=[h, t, p], description="task t of house h started up to p")
    is_clean = gp.Variable(m, "is_clean", type="binary", domain=[h, p], description="house h is clean on day p")
    busy = gp.Variable(m, "busy", type="binary", domain=p, description="work is still going on on day p")
    begun.fx[h, t, p].where[p.val < release[h]] = 0
    begun.fx[h, t, p].where[p.val >= horizon - duration[t]] = 1

    monotone = gp.Equation(m, "monotone", domain=[h, t, p])
    monotone[h, t, p].where[gp.Ord(p) > 1] = begun[h, t, p] >= begun[h, t, p.lag(1)]
    precedence = gp.Equation(m, "precedence", domain=[h, t, t2, p])
    precedence[h, before[t, t2], p] = begun[h, t2, p] <= begun[h, t, p.lag(duration[t])]
    workers = gp.Equation(m, "workers", domain=p)
    workers[p] = gp.Sum((h, t), begun[h, t, p] - begun[h, t, p.lag(duration[t])]) <= WORKERS * busy[p]
    clean_state = gp.Equation(m, "clean_state", domain=[h, t, p])
    clean_state[h, clean[t], p] = begun[h, t, p] - begun[h, t, p.lag(duration[t])] <= is_clean[h, p]
    dirty_state = gp.Equation(m, "dirty_state", domain=[h, t, p], description="including the cleaning day afterwards")
    dirty_state[h, dirty[t], p] = begun[h, t, p] - begun[h, t, p.lag(duration[t] + CLEANING_TIME)] <= 1 - is_clean[h, p]
    finish = gp.Equation(m, "finish", domain=[h, p], description="moving is over when work has ended")
    finish[h, p] = 1 - begun[h, "moving", p.lag(duration["moving"])] <= busy[p]

    model = gp.Model(m, "houses", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(p, busy[p]))
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
