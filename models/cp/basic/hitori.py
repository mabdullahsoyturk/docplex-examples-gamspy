"""Hitori puzzles: blacken cells so that no value is repeated in a line (cp/basic/hitori.py).

White cells must be connected. The CP model computes distances to the top left corner with nested minima; here a flow
sends one unit from that corner to every white cell and may only pass through white cells. The 8 x 8 puzzle and the
15 x 15 puzzle that upstream solves are both included.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "hitori.json"


def solve_puzzle(puzzle):
    n = len(puzzle)
    m = gp.Container()
    r = gp.Set(m, "r", records=[f"r{k}" for k in range(1, n + 1)])
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(1, n + 1)])
    h = gp.Set(m, "h", records=["up", "down", "left", "right"], description="directions")
    dr = gp.Parameter(m, "dr", domain=h, records=[("up", -1), ("down", 1)])
    dc = gp.Parameter(m, "dc", domain=h, records=[("left", -1), ("right", 1)])
    v = gp.Set(m, "v", records=[f"v{k}" for k in range(1, n + 1)], description="values")
    holds = gp.Set(
        m,
        "holds",
        domain=[r, c, v],
        records=[(f"r{i}", f"c{j}", f"v{q}") for i, row in enumerate(puzzle, 1) for j, q in enumerate(row, 1)],
    )
    inside = gp.Set(m, "inside", domain=[r, c, h], description="the neighbour exists")
    inside[r, c, h] = (
        (gp.Ord(r) + dr[h] >= 1) & (gp.Ord(r) + dr[h] <= n) & (gp.Ord(c) + dc[h] >= 1) & (gp.Ord(c) + dc[h] <= n)
    )
    corner = gp.Set(m, "corner", domain=[r, c], records=[("r1", "c1"), ("r1", "c2")], description="distance 0")

    white = gp.Variable(m, "white", type="binary", domain=[r, c])
    flow = gp.Variable(m, "flow", type="positive", domain=[r, c, h], description="flow out of a cell")
    source = gp.Variable(m, "source", type="positive", domain=[r, c])
    flow.fx[r, c, h].where[~inside[r, c, h]] = 0
    source.fx[r, c].where[~corner[r, c]] = 0

    not_adjacent = gp.Equation(m, "not_adjacent", domain=[r, c, h], description="no two black neighbours")
    not_adjacent[inside[r, c, h]] = white[r, c] + white[r.lead(dr[h]), c.lead(dc[h])] >= 1
    row = gp.Equation(m, "row", domain=[r, v])
    row[r, v] = gp.Sum(holds[r, c, v], white[r, c]) <= 1
    column = gp.Equation(m, "column", domain=[c, v])
    column[c, v] = gp.Sum(holds[r, c, v], white[r, c]) <= 1
    not_enclosed = gp.Equation(m, "not_enclosed", domain=[r, c])
    not_enclosed[r, c] = gp.Sum(inside[r, c, h], white[r.lead(dr[h]), c.lead(dc[h])]) >= 1
    balance = gp.Equation(m, "balance", domain=[r, c])
    balance[r, c] = (
        source[r, c] + gp.Sum(h, flow[r.lag(dr[h]), c.lag(dc[h]), h]) - gp.Sum(h, flow[r, c, h]) == white[r, c]
    )
    through = gp.Equation(m, "through", domain=[r, c], description="flow only through white cells")
    through[r, c] = gp.Sum(h, flow[r, c, h]) <= n * n * white[r, c]
    supply = gp.Equation(m, "supply", domain=[r, c])
    supply[corner[r, c]] = source[r, c] <= n * n * white[r, c]

    model = gp.Model(m, "hitori", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=4))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    is_white = {(int(q.r[1:]), int(q.c[1:])) for q in white.records.itertuples() if q.level > 0.5}
    return ["".join("." if (i, j) in is_white else "X" for j in range(1, n + 1)) for i in range(1, n + 1)]


def solve():
    puzzles = json.loads(DATA.read_text())
    return {
        "objective": 0,  # feasibility problems
        "puzzle_2": solve_puzzle(puzzles["HITORI_PROBLEM_2"]),
        "puzzle_3": solve_puzzle(puzzles["HITORI_PROBLEM_3"]),
    }


if __name__ == "__main__":
    print(solve())
