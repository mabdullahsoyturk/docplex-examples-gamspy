"""Repairing infeasible models with elastic constraints (mp/jupyter/infeasible.ipynb).

The docplex relaxer first minimises the (weighted) sum of relaxations and then the original objective. Both
stages are written out here for the cyclic model, the pasta model with doubled demand, without and with
priorities, and the small integer model. The conflict refiner has no counterpart and is left out.
"""

import gamspy as gp

COSTS = {"kluski": 0.6, "capellini": 0.8, "fettucine": 0.3}
DEMANDS = {"kluski": 10, "capellini": 20, "fettucine": 30}
CAPACITY = {"flour": 40, "eggs": 60}
CONSUMPTION = [
    ("kluski", "flour", 0.5),
    ("kluski", "eggs", 0.2),
    ("capellini", "flour", 0.4),
    ("capellini", "eggs", 0.4),
    ("fettucine", "flour", 0.3),
    ("fettucine", "eggs", 0.6),
]


def run(m, name, equations, objective, problem="LP"):
    model = gp.Model(m, name, equations=equations, problem=problem, sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    if model.status == gp.ModelStatus.OptimalGlobal:
        return model.objective_value
    assert model.status in (
        gp.ModelStatus.InfeasibleGlobal,
        gp.ModelStatus.IntegerInfeasible,
        gp.ModelStatus.InfeasibleNoSolution,
    )
    return None


def cyclic():
    """x + 1 <= y, y + 1 <= z, z + 1 <= x, x + y + z <= 33."""
    m = gp.Container()
    v = gp.Set(m, "v", records=["x", "y", "z"])
    x = gp.Variable(m, "x", type="positive", domain=v)
    s = gp.Variable(m, "s", type="positive", domain=v)
    total = gp.Variable(m, "total", type="positive", description="total relaxation")
    chain = gp.Equation(m, "chain", domain=v)
    chain[v] = x[v.lead(1, "circular")] + s[v] >= x[v] + 1
    limit = gp.Equation(m, "limit")
    limit[...] = gp.Sum(v, x[v]) <= 33
    define = gp.Equation(m, "define")
    define[...] = total == gp.Sum(v, s[v])
    everything = [chain, limit, define]
    total.up[...] = 0
    assert run(m, "original", everything, 1 * x["z"]) is None
    total.up[...] = gp.SpecialValues.POSINF
    relaxation = run(m, "stage1", everything, 1 * total)
    total.up[...] = relaxation
    return {"relaxation": relaxation, "min_z": run(m, "stage2", everything, 1 * x["z"])}


def pasta():
    m = gp.Container()
    p = gp.Set(m, "p", records=list(COSTS))
    r = gp.Set(m, "r", records=list(CAPACITY))
    cost = gp.Parameter(m, "cost", domain=p, records=list(COSTS.items()))
    demand = gp.Parameter(m, "demand", domain=p, records=list(DEMANDS.items()))
    capacity = gp.Parameter(m, "capacity", domain=r, records=list(CAPACITY.items()))
    consumption = gp.Parameter(m, "consumption", domain=[p, r], records=CONSUMPTION)
    weight = gp.Parameter(m, "weight", records=1, description="weight of the resource constraints")
    q = gp.Variable(m, "q", type="positive", domain=p)
    short = gp.Variable(m, "short", type="positive", domain=p, description="relaxation of the demand")
    extra = gp.Variable(m, "extra", type="positive", domain=r, description="relaxation of the capacity")
    total = gp.Variable(m, "total", type="positive")
    meet = gp.Equation(m, "meet", domain=p)
    meet[p] = q[p] + short[p] >= demand[p]
    limit = gp.Equation(m, "limit", domain=r)
    limit[r] = gp.Sum(p, consumption[p, r] * q[p]) <= capacity[r] + extra[r]
    define = gp.Equation(m, "define")
    define[...] = total == gp.Sum(p, short[p]) + weight * gp.Sum(r, extra[r])
    everything, spent = [meet, limit, define], gp.Sum(p, cost[p] * q[p])

    total.up[...] = 0
    result = {"original": run(m, "original", everything, spent)}
    demand[p] = 2 * demand[p]
    result["doubled"] = run(m, "doubled", everything, spent)
    for name, value in (("equal", 1), ("priorities", 100)):
        weight[...] = value
        total.up[...] = gp.SpecialValues.POSINF
        total.up[...] = run(m, f"{name}_1", everything, 1 * total)
        result[name] = {
            "objective": run(m, f"{name}_2", everything, spent),
            "flour": extra.toDict()["flour"],
            "kluski": short.toDict()["kluski"],
        }
    return result


def small_integer():
    """i + j + k + l <= 2 with four integers >= 1; the sum or the lower bounds can be relaxed."""
    result = {}
    for name in ("sum", "bounds"):
        m = gp.Container()
        v = gp.Set(m, "v", records=["i", "j", "k", "l"])
        x = gp.Variable(m, "x", type="integer", domain=v)
        s = gp.Variable(m, "s", type="positive", domain=v)
        t = gp.Variable(m, "t", type="positive")
        (s if name == "sum" else t).up[(v if name == "sum" else ...)] = 0
        lower = gp.Equation(m, "lower", domain=v)
        lower[v] = x[v] + s[v] >= 1
        most = gp.Equation(m, "most")
        most[...] = gp.Sum(v, x[v]) <= 2 + t
        result[name] = run(m, "relaxed", [lower, most], t + gp.Sum(v, s[v]), "MIP")
    return result


def solve():
    result = {"cyclic": cyclic(), "pasta": pasta(), "small_integer": small_integer()}
    result["objective"] = result["pasta"]["equal"]["objective"]
    return result


if __name__ == "__main__":
    print(solve())
