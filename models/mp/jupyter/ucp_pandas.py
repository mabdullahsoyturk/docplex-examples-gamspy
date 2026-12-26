"""Unit commitment with ramping, up/down times and a CO2 trade-off (mp/jupyter/ucp_pandas.ipynb).

Ten units over 192 periods. `solve()` returns the total cost, the least CO2 cost, the least economic cost and the
CO2/economic frontier with 4 steps (50 in the notebook). As upstream, the first possible position of each up-time
and down-time window is skipped, so the windows start one period late.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data"
CO2_COST = {"coal": 30, "gas": 5, "diesel": 15}
FIELDS = [
    "initial", "min_gen", "max_gen", "min_uptime", "min_downtime", "ramp_up", "ramp_down", "start_cost", "fixed_cost",
    "variable_cost",
]  # fmt: skip
UNITS = {
    "coal1": (400, 100, 425, 15, 9, 212, 183, 5000, 208.61, 22.536),
    "coal2": (350, 140, 365, 15, 8, 150, 198, 4550, 117.37, 31.985),
    "gas1": (205, 78, 220, 6, 7, 101.2, 95.6, 1320, 174.12, 70.5),
    "gas2": (52, 52, 210, 5, 4, 94.8, 101.7, 1291, 172.75, 69),
    "gas3": (155, 54.25, 165, 5, 3, 58, 77.5, 1280, 95.353, 32.146),
    "gas4": (150, 39, 158, 4, 2, 50, 60, 1105, 144.52, 54.84),
    "diesel1": (78, 17.4, 90, 3, 2, 40, 24, 560, 54.417, 40.222),
    "diesel2": (76, 15.2, 87, 3, 2, 60, 45, 554, 54.551, 40.522),
    "diesel3": (0, 4, 20, 1, 1, 20, 20, 300, 79.638, 116.33),
    "diesel4": (0, 2.4, 12, 1, 1, 12, 12, 250, 16.259, 76.642),
}
STEPS = 4


def solve():
    load = json.loads((DATA / "ucp_demand.json").read_text())["raw_demand"]
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(1, len(load) + 1)], description="periods")
    tt = gp.Alias(m, "tt", alias_with=t)
    u = gp.Set(m, "u", records=list(UNITS), description="units")
    f = gp.Set(m, "f", records=FIELDS)
    unit = gp.Parameter(
        m, "unit", domain=[u, f], records=[(k, a, v) for k, row in UNITS.items() for a, v in zip(FIELDS, row)]
    )
    co2_cost = gp.Parameter(m, "co2_cost", domain=u, records=[(k, CO2_COST[k.rstrip("1234")]) for k in UNITS])
    demand = gp.Parameter(m, "demand", domain=t, records=[(f"t{k}", v) for k, v in enumerate(load, 1)])

    on = gp.Variable(m, "on", type="binary", domain=[u, t])
    start = gp.Variable(m, "start", type="binary", domain=[u, t])
    stop = gp.Variable(m, "stop", type="positive", domain=[u, t])
    output = gp.Variable(m, "output", type="positive", domain=[u, t])
    stop.up[u, t] = 1

    max_gen = gp.Equation(m, "max_gen", domain=[u, t])
    max_gen[u, t] = output[u, t] <= unit[u, "max_gen"] * on[u, t]
    min_gen = gp.Equation(m, "min_gen", domain=[u, t])
    min_gen[u, t] = output[u, t] >= unit[u, "min_gen"] * on[u, t]
    was_on = gp.Parameter(m, "was_on", domain=u, description="unit runs before the first period")
    was_on[u] = gp.Number(1).where[unit[u, "initial"] > 0]
    # units that run initially cannot start in period 1, idle units cannot stop
    start.fx[u, t].where[t.first & was_on[u]] = 0
    stop.fx[u, t].where[t.first & ~was_on[u]] = 0
    switch = gp.Equation(m, "switch", domain=[u, t])
    switch[u, t] = on[u, t] - on[u, t.lag(1)] - was_on[u].where[t.first] == start[u, t] - stop[u, t]
    before = output[u, t.lag(1)] + unit[u, "initial"].where[t.first]
    ramp_up = gp.Equation(m, "ramp_up", domain=[u, t])
    ramp_up[u, t] = output[u, t] - before <= unit[u, "ramp_up"]
    ramp_down = gp.Equation(m, "ramp_down", domain=[u, t])
    ramp_down[u, t] = before - output[u, t] <= unit[u, "ramp_down"]
    min_up = gp.Equation(m, "min_up", domain=[u, t])
    min_up[u, t].where[gp.Ord(t) > unit[u, "min_uptime"]] = (
        gp.Sum(tt.where[(gp.Ord(tt) <= gp.Ord(t)) & (gp.Ord(tt) > gp.Ord(t) - unit[u, "min_uptime"])], start[u, tt])
        <= on[u, t]
    )
    min_down = gp.Equation(m, "min_down", domain=[u, t])
    min_down[u, t].where[gp.Ord(t) > unit[u, "min_downtime"]] = (
        gp.Sum(tt.where[(gp.Ord(tt) <= gp.Ord(t)) & (gp.Ord(tt) > gp.Ord(t) - unit[u, "min_downtime"])], stop[u, tt])
        <= 1 - on[u, t]
    )
    meet = gp.Equation(m, "meet", domain=t)
    meet[t] = gp.Sum(u, output[u, t]) >= demand[t]

    economic = gp.Variable(m, "economic")
    co2 = gp.Variable(m, "co2")
    def_economic = gp.Equation(m, "def_economic")
    def_economic[...] = economic == gp.Sum(
        (u, t),
        unit[u, "fixed_cost"] * on[u, t]
        + unit[u, "variable_cost"] * output[u, t]
        + unit[u, "start_cost"] * start[u, t],
    )
    def_co2 = gp.Equation(m, "def_co2")
    def_co2[...] = co2 == gp.Sum((u, t), co2_cost[u] * output[u, t])

    def minimise(name, objective):
        model = gp.Model(m, name, equations=m.getEquations(), problem="MIP", sense="min", objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    result = {
        "objective": minimise("total", economic + co2),
        "min_co2": minimise("cleanest", 1 * co2),
        "min_economic": minimise("cheapest", 1 * economic),
    }
    result["co2_at_min_economic"] = float(co2.toValue())
    frontier = []
    for k in range(STEPS):
        co2.up[...] = result["min_co2"] + k * (result["co2_at_min_economic"] - result["min_co2"]) / STEPS + 1e-5
        frontier.append(minimise(f"frontier{k}", 1 * economic))
    result["frontier"] = frontier
    return result


if __name__ == "__main__":
    print(solve())
