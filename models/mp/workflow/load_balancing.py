"""Assignment of cloud users to servers with three ranked goals (mp/workflow/load_balancing.py).

The goals are optimised one after the other (active servers, migrations, largest number of sleeping
processes on a server); each optimum is fixed before the next solve.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data"
MAX_PROCESSES = 50


def solve():
    data = json.loads((DATA / "load_balancing.json").read_text())
    users = data["USERS"]
    m = gp.Container()
    s = gp.Set(m, "s", records=data["SERVERS"], description="servers")
    u = gp.Set(m, "u", records=[row[0] for row in users], description="users")
    running = gp.Parameter(m, "running", domain=u, records=[(row[0], row[1]) for row in users])
    sleeping = gp.Parameter(m, "sleeping", domain=u, records=[(row[0], row[2]) for row in users])
    current = gp.Set(m, "current", domain=[u, s], records=[(row[0], row[3]) for row in users])

    active = gp.Variable(m, "active", type="binary", domain=s)
    assign = gp.Variable(m, "assign", type="binary", domain=[u, s])
    servers = gp.Variable(m, "servers", description="number of active servers")
    migrations = gp.Variable(m, "migrations")
    max_sleeping = gp.Variable(m, "max_sleeping", type="positive")

    capacity = gp.Equation(m, "capacity", domain=s)
    capacity[s] = gp.Sum(u, running[u] * assign[u, s]) <= MAX_PROCESSES
    to_active = gp.Equation(m, "to_active", domain=[u, s])
    to_active[u, s] = assign[u, s] <= active[s]
    unique = gp.Equation(m, "unique", domain=u)
    unique[u] = gp.Sum(s, assign[u, s]) == 1
    def_servers = gp.Equation(m, "def_servers")
    def_servers[...] = servers == gp.Sum(s, active[s])
    def_migrations = gp.Equation(m, "def_migrations")
    def_migrations[...] = migrations == gp.Sum(gp.Domain(u, s).where[~current[u, s]], assign[u, s])
    def_sleeping = gp.Equation(m, "def_sleeping", domain=s)
    def_sleeping[s] = gp.Sum(u, sleeping[u] * assign[u, s]) <= max_sleeping

    values = {}
    for goal in (servers, migrations, max_sleeping):
        model = gp.Model(m, f"min_{goal.name}", equations=m.getEquations(), problem="MIP", sense="min", objective=goal)
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
        assert model.status == gp.ModelStatus.OptimalGlobal
        values[goal.name] = round(model.objective_value)
        goal.up[...] = values[goal.name]
    return {"objective": list(values.values()), **values}


if __name__ == "__main__":
    print(solve())
