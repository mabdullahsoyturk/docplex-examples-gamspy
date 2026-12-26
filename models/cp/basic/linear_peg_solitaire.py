"""Linear peg solitaire: swap six red and six blue pegs in 48 moves (cp/basic/linear_peg_solitaire.py).

Red pegs move right and blue pegs move left, by one or two holes. The element constraints on the state become
flow equations: a peg of a colour in hole p stays there until it moves.
"""

import gamspy as gp

PEGS = 6
SIZE = 2 * PEGS + 1
MOVES = PEGS * (PEGS + 2)


def replay(moves):
    """Play the moves on a list and return the final position."""
    state = ["R"] * PEGS + ["."] + ["B"] * PEGS
    for origin, target in moves:
        assert state[target] == "."
        assert abs(target - origin) in (1, 2) and state[origin] == ("R" if target > origin else "B")
        state[origin], state[target] = ".", state[origin]
    return "".join(state)


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(MOVES + 1)], description="moves")
    p = gp.Set(m, "p", records=[f"p{k}" for k in range(SIZE)], description="holes")
    c = gp.Set(m, "c", records=["R", "B"], description="colours")
    s = gp.Set(m, "s", records=[1, 2], description="step length")
    direction = gp.Parameter(m, "direction", domain=c, records=[("R", 1), ("B", -1)])
    at = gp.Variable(m, "at", type="binary", domain=[t, c, p], description="peg of colour c in hole p before move t")
    move = gp.Variable(m, "move", type="binary", domain=[t, c, p, s], description="that peg makes move t")

    for k in range(SIZE):
        for color, side in (("R", k < PEGS), ("B", k > PEGS)):
            at.fx["t0", color, f"p{k}"] = int(side)
            at.fx[f"t{MOVES}", color, f"p{SIZE - 1 - k}"] = int(side)

    not_last = gp.Ord(t) < gp.Card(t)
    inside = (gp.Ord(p) + direction[c] * s.val >= 1) & (gp.Ord(p) + direction[c] * s.val <= SIZE)
    move.fx[t, c, p, s].where[~(not_last & inside)] = 0

    one_move = gp.Equation(m, "one_move", domain=t)
    one_move[t].where[not_last] = gp.Sum((c, p, s), move[t, c, p, s]) == 1
    leave = gp.Equation(m, "leave", domain=[t, c, p], description="the peg that moves is there")
    leave[t, c, p].where[not_last] = gp.Sum(s, move[t, c, p, s]) <= at[t, c, p]
    single = gp.Equation(m, "single", domain=[t, p], description="at most one peg per hole")
    single[t, p] = gp.Sum(c, at[t, c, p]) <= 1
    arrivals = gp.Sum(s, move[t, c, p.lag(direction[c] * s.val), s])
    flow = gp.Equation(m, "flow", domain=[t, c, p])
    flow[t, c, p].where[not_last] = at[t.lead(1), c, p] == at[t, c, p] - gp.Sum(s, move[t, c, p, s]) + arrivals
    empty = gp.Equation(m, "empty", domain=[t, p], description="the target is empty before the move")
    empty[t, p].where[not_last] = (
        gp.Sum((c, s), move[t, c, p.lag(direction[c] * s.val), s]) + gp.Sum(c, at[t, c, p]) <= 1
    )

    model = gp.Model(m, "pegs", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    done = [q for q in move.records.itertuples() if q.level > 0.5]
    done = sorted((int(q.t[1:]), int(q.p[1:]), int(q.s) * (1 if q.c == "R" else -1)) for q in done)
    return {
        "objective": 0,  # feasibility problem
        "moves": len(done),
        "final": replay([(p, p + step) for _, p, step in done]),
    }


if __name__ == "__main__":
    print(solve())
