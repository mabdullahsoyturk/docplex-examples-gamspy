"""Nurse scheduling from the Excel workbook: salary cost, then fairness (mp/jupyter/nurses_pandas.ipynb).

Compared with modeling/nurses.py this model has no skills and no maximum staffing, counts shifts instead of
hours, and measures fairness against a constant average. `solve()` covers the three solves of the notebook
and the two ranked solves of nurses_pandas-multi_objective.ipynb.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MAX_WORK_TIME = 40


def solve():
    data = json.loads((DATA / "nurses_xls.json").read_text())
    nurses = data["Nurses"]
    shifts = {}
    for n, (_, day, start, end, low, _) in enumerate(data["Shifts"]):
        dow = DAYS.index(day.strip().lower())
        shifts[f"s{n}"] = {
            "dow": dow,
            "begin": 24 * dow + start,
            "end": 24 * dow + end + (24 if start >= end else 0),
            "low": low,
        }
    average = sum(v["low"] for v in shifts.values()) / len(nurses)

    m = gp.Container()
    n = gp.Set(m, "n", records=[row[0] for row in nurses], description="nurses")
    n2 = gp.Alias(m, "n2", alias_with=n)
    s = gp.Set(m, "s", records=list(shifts), description="shifts")
    s2 = gp.Alias(m, "s2", alias_with=s)
    pay = gp.Parameter(m, "pay", domain=n, records=[(row[0], row[3]) for row in nurses])
    hours = gp.Parameter(m, "hours", domain=s, records=[(k, v["end"] - v["begin"]) for k, v in shifts.items()])
    low = gp.Parameter(m, "low", domain=s, records=[(k, v["low"]) for k, v in shifts.items()])
    pairs = [
        (a, b)
        for a, x in shifts.items()
        for b, y in shifts.items()
        if a < b and y["end"] > x["begin"] and y["begin"] < x["end"]
    ]
    overlap = gp.Set(m, "overlap", domain=[s, s2], records=pairs)
    days_off = [(who, DAYS.index(day.strip().lower())) for who, day in data["NurseVacations"]]
    vacation = gp.Set(
        m,
        "vacation",
        domain=[n, s],
        records=[(who, k) for who, dow in days_off for k, v in shifts.items() if v["dow"] == dow],
    )
    together = gp.Set(m, "together", domain=[n, n2], records=data["NurseAssociations"])
    apart = gp.Set(m, "apart", domain=[n, n2], records=data["NurseIncompatibilities"])

    assign = gp.Variable(m, "assign", type="binary", domain=[n, s])
    over = gp.Variable(m, "over", type="positive", domain=n, description="shifts above the average")
    under = gp.Variable(m, "under", type="positive", domain=n, description="shifts below the average")
    salary = gp.Variable(m, "salary")
    deviation = gp.Variable(m, "deviation")
    assign.up[n, s].where[vacation[n, s]] = 0

    max_time = gp.Equation(m, "max_time", domain=n)
    max_time[n] = gp.Sum(s, hours[s] * assign[n, s]) <= MAX_WORK_TIME
    no_overlap = gp.Equation(m, "no_overlap", domain=[n, s, s2])
    no_overlap[n, s, s2].where[overlap[s, s2]] = assign[n, s] + assign[n, s2] <= 1
    at_least = gp.Equation(m, "at_least", domain=s)
    at_least[s] = gp.Sum(n, assign[n, s]) >= low[s]
    same_shift = gp.Equation(m, "same_shift", domain=[n, n2, s])
    same_shift[n, n2, s].where[together[n, n2]] = assign[n, s] == assign[n2, s]
    not_together = gp.Equation(m, "not_together", domain=[n, n2, s])
    not_together[n, n2, s].where[apart[n, n2]] = assign[n, s] + assign[n2, s] <= 1
    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = gp.Sum(s, assign[n, s]) == average + over[n] - under[n]
    def_salary = gp.Equation(m, "def_salary")
    def_salary[...] = salary == gp.Sum((n, s), pay[n] * hours[s] * assign[n, s])
    def_deviation = gp.Equation(m, "def_deviation")
    def_deviation[...] = deviation == gp.Sum(n, over[n] + under[n])

    def minimize(name, objective):
        model = gp.Model(m, name, equations=m.getEquations(), problem="MIP", sense="min", objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    result = {
        "objective": minimize("cheapest", salary),
        "salary_plus_deviation": minimize("blended", salary + deviation),
        "min_deviation": minimize("fairest", deviation),
    }
    deviation.up[...] = result["min_deviation"] + 1e-6
    result["fair_then_cheap"] = minimize("fair_then_cheap", salary)
    deviation.up[...] = gp.SpecialValues.POSINF
    salary.up[...] = result["objective"] + 1e-6
    result["cheap_then_fair"] = minimize("cheap_then_fair", deviation)
    return result


if __name__ == "__main__":
    print(solve())
