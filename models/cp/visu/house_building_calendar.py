"""Five houses built by two workers with days off (cp/visu/house_building_calendar.py).

Work is suspended on weekends and days off (intensity functions). Each worker gets an own time axis that contains
only the working days; precedences compare calendar days. The houses are identical, so the model counts how
many houses have a task started: the k-th start of every task belongs to the k-th house.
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
HORIZON = 730
DAYS_OFF = {
    "Joe": [(5, 12), (124, 131), (215, 236), (369, 376), (495, 502), (579, 600)],
    "Jim": [(26, 40), (201, 225), (306, 313), (397, 411), (565, 579)],
}
JOE_TASKS = {"masonry", "carpentry", "roofing", "facade", "garden"}


def working_days(worker):
    off = {day for a, b in DAYS_OFF[worker] for day in range(a, b)}
    return [day for day in range(HORIZON) if day % 7 < 5 and day not in off]


def solve():
    days = {w: working_days(w) for w in DAYS_OFF}
    limit = 425  # working days in the model, more than 638 calendar days

    m = gp.Container()
    d = gp.Set(m, "d", records=range(limit), description="working days of a worker")
    e = gp.Alias(m, "e", alias_with=d)
    w = gp.Set(m, "w", records=list(DAYS_OFF), description="workers")
    t = gp.Set(m, "t", records=list(DURATION), description="tasks")
    t2 = gp.Alias(m, "t2", alias_with=t)
    does = gp.Set(m, "does", domain=[w, t], records=[("Joe" if k in JOE_TASKS else "Jim", k) for k in DURATION])
    before = gp.Set(m, "before", domain=[t, t2], records=PRECEDENCES)
    duration = gp.Parameter(m, "duration", domain=t, records=list(DURATION.items()))
    calendar = gp.Parameter(
        m, "calendar", domain=[w, d], records=[(k, n, days[k][n]) for k in days for n in range(limit) if days[k][n]]
    )
    # done_by[t, t2, d]: number of start days of t that are finished when working day d of the worker of t2 begins
    done_by = gp.Parameter(m, "done_by", domain=[t, t2, d], records=done_by_records(days, limit))

    begun = gp.Variable(m, "begun", type="integer", domain=[t, d], description="houses with task t started up to d")
    busy = gp.Variable(m, "busy", type="binary", domain=d, description="Jim, who does the last task, still works on d")
    begun.up[t, d] = HOUSES
    begun.fx[t, d].where[d.val >= limit - duration[t]] = HOUSES

    monotone = gp.Equation(m, "monotone", domain=[t, d])
    monotone[t, d].where[gp.Ord(d) > 1] = begun[t, d] >= begun[t, d.lag(1)]
    one_task = gp.Equation(m, "one_task", domain=[w, d], description="a worker does one task at a time")
    one_task[w, d] = gp.Sum(does[w, t], begun[t, d] - begun[t, d.lag(duration[t])]) <= (
        1 - (1 - busy[d]).where[gp.Ord(w) == 2]
    )
    precedence = gp.Equation(m, "precedence", domain=[t, t2, d])
    precedence[before[t, t2], d] = begun[t2, d] <= gp.Sum(e.where[gp.Ord(e) == done_by[t, t2, d]], begun[t, e])
    no_gap = gp.Equation(m, "no_gap", domain=d)
    no_gap[d].where[gp.Ord(d) > 1] = busy[d] <= busy[d.lag(1)]
    makespan = gp.Sum(
        d, (calendar["Jim", d] - calendar["Jim", d.lag(1)] + gp.Number(1).where[gp.Ord(d) == 1]) * busy[d]
    )

    model = gp.Model(m, "houses", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(
        solver="CPLEX",
        options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600),
        solver_options={"mipemphasis": 1},
    )
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": round(model.objective_value)}


def done_by_records(days, limit):
    def worker(task):
        return "Joe" if task in JOE_TASKS else "Jim"

    for a, b in PRECEDENCES:
        first, second, n = days[worker(a)], days[worker(b)], 0
        for d in range(limit):
            while n < limit and n + DURATION[a] <= len(first) and first[n + DURATION[a] - 1] < second[d]:
                n += 1
            if n:
                yield a, b, d, n


if __name__ == "__main__":
    print(solve())
