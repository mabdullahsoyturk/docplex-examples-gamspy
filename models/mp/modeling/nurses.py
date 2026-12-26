"""Nurse scheduling with a blended and with a ranked objective (mp/modeling/nurses.py, nurses_multiobj.py).

The first solve minimises salary + unfairness + number of assignments. The second optimises the three
terms one after the other, fixing each optimum. The ranked script does not state "at least one nurse per
shift" separately; every shift has a minimum requirement of at least one, so the models agree.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MAX_WORK_TIME = 40


def solve():
    data = json.loads((DATA / "nurses.json").read_text())
    nurses = data["NURSES"]
    shifts = {}
    for n, (dept, day, start, end, low, high) in enumerate(data["SHIFTS"]):
        begin = 24 * DAYS.index(day) + start
        finish = 24 * DAYS.index(day) + end + (24 if end <= start else 0)
        shifts[f"s{n}"] = {"dept": dept, "day": day, "begin": begin, "end": finish, "low": low, "high": high}

    m = gp.Container()
    n = gp.Set(m, "n", records=[row[0] for row in nurses], description="nurses")
    n2 = gp.Alias(m, "n2", alias_with=n)
    s = gp.Set(m, "s", records=list(shifts), description="shifts")
    s2 = gp.Alias(m, "s2", alias_with=s)
    pay = gp.Parameter(m, "pay", domain=n, records=[(row[0], row[3]) for row in nurses])
    hours = gp.Parameter(m, "hours", domain=s, records=[(k, v["end"] - v["begin"]) for k, v in shifts.items()])
    low = gp.Parameter(m, "low", domain=s, records=[(k, v["low"]) for k, v in shifts.items()])
    high = gp.Parameter(m, "high", domain=s, records=[(k, v["high"]) for k, v in shifts.items()])
    overlap = gp.Set(
        m,
        "overlap",
        domain=[s, s2],
        records=[
            (a, b)
            for a, x in shifts.items()
            for b, y in shifts.items()
            if a < b and y["end"] > x["begin"] and y["begin"] < x["end"]
        ],
    )
    vacation = gp.Set(
        m,
        "vacation",
        domain=[n, s],
        records=[(who, k) for who, day in data["VACATIONS"] for k, v in shifts.items() if v["day"] == day],
    )
    together = gp.Set(m, "together", domain=[n, n2], records=data["NURSE_ASSOCIATIONS"])
    apart = gp.Set(m, "apart", domain=[n, n2], records=data["NURSE_INCOMPATIBILITIES"])
    dept, skill, required = data["SKILL_REQUIREMENTS"][0]
    skilled = gp.Set(
        m, "skilled", domain=n, records=[who for who, skills in data["NURSE_SKILLS"].items() if skill in skills]
    )
    needs_skill = gp.Set(m, "needs_skill", domain=s, records=[k for k, v in shifts.items() if v["dept"] == dept])

    assign = gp.Variable(m, "assign", type="binary", domain=[n, s])
    work = gp.Variable(m, "work", type="positive", domain=n, description="work time")
    over = gp.Variable(m, "over", type="positive", domain=n, description="hours above the average")
    under = gp.Variable(m, "under", type="positive", domain=n, description="hours below the average")
    average = gp.Variable(m, "average", type="positive")
    salary = gp.Variable(m, "salary")
    unfairness = gp.Variable(m, "unfairness")
    assignments = gp.Variable(m, "assignments")
    work.up[n] = MAX_WORK_TIME
    assign.up[n, s].where[vacation[n, s]] = 0

    def_average = gp.Equation(m, "def_average")
    def_average[...] = gp.Card(n) * average == gp.Sum(n, work[n])
    def_work = gp.Equation(m, "def_work", domain=n)
    def_work[n] = work[n] == gp.Sum(s, hours[s] * assign[n, s])
    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = work[n] == average + over[n] - under[n]
    no_overlap = gp.Equation(m, "no_overlap", domain=[n, s, s2])
    no_overlap[n, s, s2].where[overlap[s, s2]] = assign[n, s] + assign[n, s2] <= 1
    at_least = gp.Equation(m, "at_least", domain=s)
    at_least[s] = gp.Sum(n, assign[n, s]) >= low[s]
    at_most = gp.Equation(m, "at_most", domain=s)
    at_most[s] = gp.Sum(n, assign[n, s]) <= high[s]
    skill_level = gp.Equation(m, "skill_level", domain=s)
    skill_level[needs_skill[s]] = gp.Sum(skilled[n], assign[n, s]) >= required
    same_shift = gp.Equation(m, "same_shift", domain=[n, n2, s])
    same_shift[n, n2, s].where[together[n, n2]] = assign[n, s] == assign[n2, s]
    not_together = gp.Equation(m, "not_together", domain=[n, n2, s])
    not_together[n, n2, s].where[apart[n, n2]] = assign[n, s] + assign[n2, s] <= 1
    def_salary = gp.Equation(m, "def_salary")
    def_salary[...] = salary == gp.Sum((n, s), pay[n] * hours[s] * assign[n, s])
    def_unfairness = gp.Equation(m, "def_unfairness")
    def_unfairness[...] = unfairness == gp.Sum(n, over[n] + under[n])
    def_assignments = gp.Equation(m, "def_assignments")
    def_assignments[...] = assignments == gp.Sum((n, s), assign[n, s])

    options = gp.Options(relative_optimality_gap=0, threads=4)
    blended = gp.Model(
        m,
        "blended",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=salary + unfairness + assignments,
    )
    blended.solve(options=options)
    assert blended.status == gp.ModelStatus.OptimalGlobal

    ranked = []
    for goal in (salary, unfairness, assignments):
        model = gp.Model(m, f"min_{goal.name}", equations=m.getEquations(), problem="MIP", sense="min", objective=goal)
        model.solve(options=options)
        assert model.status == gp.ModelStatus.OptimalGlobal
        ranked.append(model.objective_value)
        goal.up[...] = model.objective_value + 1e-6
    return {"objective": blended.objective_value, "ranked": ranked}


if __name__ == "__main__":
    print(solve())
