"""Season schedule of a league with two divisions (mp/modeling/sport_scheduling.py).

`solve()` runs the instance of the script (8 teams per division, 37 weeks) and the smaller one of the
notebook (5 teams per division, 9 weeks). As upstream, a game counts as divisional when team 2 is at most
the division size or team 1 is above it. The script numbers teams and weeks from 1; the notebook
numbers both from 0, which puts one team too many in the first division and is kept here.
"""

import gamspy as gp


def schedule(teams_per_division, intra, inter, first_index):
    n = teams_per_division
    teams = range(first_index, first_index + 2 * n)
    nb_weeks = (n - 1) * intra + n * inter
    matches = [(i, j, j <= n or i > n) for i in teams for j in teams if i < j]

    m = gp.Container()
    w = gp.Set(m, "w", records=[f"w{first_index + k}" for k in range(nb_weeks)], description="weeks")
    t = gp.Set(m, "t", records=[f"t{i}" for i in teams], description="teams")
    k = gp.Set(m, "k", records=[f"m{i}_{j}" for i, j, _ in matches], description="matches")
    plays_in = gp.Set(
        m, "plays_in", domain=[t, k], records=[(f"t{i}", f"m{a}_{b}") for a, b, _ in matches for i in (a, b)]
    )
    divisional = gp.Set(m, "divisional", domain=k, records=[f"m{i}_{j}" for i, j, d in matches if d])
    first_half = gp.Set(m, "first_half", domain=w, records=[f"w{first_index + q}" for q in range(nb_weeks // 2)])
    games = gp.Parameter(m, "games", domain=k, records=[(f"m{i}_{j}", intra if d else inter) for i, j, d in matches])
    gain = gp.Parameter(
        m, "gain", domain=w, records=[(f"w{q}", q * q) for q in range(first_index, first_index + nb_weeks)]
    )

    play = gp.Variable(m, "play", type="binary", domain=[k, w])

    count = gp.Equation(m, "count", domain=k)
    count[k] = gp.Sum(w, play[k, w]) == games[k]
    once = gp.Equation(m, "once", domain=[w, t], description="each team plays exactly once a week")
    once[w, t] = gp.Sum(plays_in[t, k], play[k, w]) == 1
    apart = gp.Equation(m, "apart", domain=[k, w], description="no rematch in the next week")
    apart[k, w].where[~w.last] = play[k, w] + play[k, w.lead(1)] <= 1
    early = gp.Equation(m, "early", domain=t, description="divisional games in the first half")
    early[t] = (
        gp.Sum(gp.Domain(k, first_half).where[plays_in[t, k] & divisional[k]], play[k, first_half]) >= nb_weeks // 3
    )

    model = gp.Model(
        m,
        "sports",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum((divisional[k], w), gain[w] * play[k, w]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {"objective": schedule(8, 3, 2, first_index=1), "notebook_objective": schedule(5, 1, 1, first_index=0)}


if __name__ == "__main__":
    print(solve())
