"""Sports league schedule with the matches of a division late in the season (cp/jupyter/sports_scheduling.ipynb).

Two divisions of five teams, every pair plays twice, 18 weeks. The integer variables "week of the i-th match" become one
binary per pair and week; the matches of a pair are interchangeable, so they are not numbered. Two slips of the
notebook are kept: the division test compares 0-based team numbers with 1-based limits, which puts six teams
in the first division, and the objective rewards late weeks for pairs from different divisions.
"""

import gamspy as gp

TEAMS_IN_DIVISION = 5
TEAMS = 2 * TEAMS_IN_DIVISION
MATCHES = 2
WEEKS = (TEAMS_IN_DIVISION - 1) * MATCHES + TEAMS_IN_DIVISION * MATCHES


def solve():
    m = gp.Container()
    w = gp.Set(m, "w", records=range(1, WEEKS + 1), description="weeks")
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(TEAMS)], description="teams")
    t2 = gp.Alias(m, "t2", alias_with=t)
    pair = gp.Set(m, "pair", domain=[t, t2], description="pairs of teams")
    pair[t, t2] = gp.Ord(t) < gp.Ord(t2)
    first = gp.Set(m, "first", domain=t, records=[f"t{k}" for k in range(TEAMS) if k <= TEAMS_IN_DIVISION])
    intra = gp.Set(m, "intra", domain=[t, t2], description="pairs of one division")
    intra[pair[t, t2]] = (first[t] & first[t2]) | (~first[t] & ~first[t2])

    plays = gp.Variable(m, "plays", type="binary", domain=[t, t2, w], description="t and t2 play in week w")
    matches = gp.Equation(m, "matches", domain=[t, t2])
    matches[pair[t, t2]] = gp.Sum(w, plays[t, t2, w]) == MATCHES
    one_match = gp.Equation(m, "one_match", domain=[t, w])
    one_match[t, w] = gp.Sum(pair[t, t2], plays[t, t2, w]) + gp.Sum(pair[t2, t], plays[t2, t, w]) == 1
    first_half = gp.Equation(m, "first_half", description="matches inside a division in weeks 1 to WEEKS/2 - 1")
    # upstream sums over ordered pairs, so every match counts twice
    first_half[...] = 2 * gp.Sum(gp.Domain(t, t2, w).where[intra[t, t2] & (w.val < WEEKS // 2)], plays[t, t2, w]) >= (
        WEEKS // 3
    )

    model = gp.Model(
        m,
        "sports",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=2 * gp.Sum(gp.Domain(t, t2, w).where[pair[t, t2] & ~intra[t, t2]], w.val * plays[t, t2, w]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.99, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {"objective": round(model.objective_value)}


if __name__ == "__main__":
    print(solve())
