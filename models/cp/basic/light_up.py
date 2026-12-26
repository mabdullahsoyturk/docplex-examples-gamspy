"""Light Up puzzle with as few bulbs as possible (cp/basic/light_up.py).

The third, 20 x 20 puzzle is solved, as upstream.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "light_up.json"


def segments(puzzle):
    """Maximal horizontal and vertical runs of empty cells."""
    height, width = len(puzzle), len(puzzle[0])
    lines = [[(r, c) for c in range(width)] for r in range(height)]
    lines += [[(r, c) for r in range(height)] for c in range(width)]
    for line in lines:
        run = []
        for r, c in line:
            if puzzle[r][c] == " ":
                run.append((r, c))
            elif run:
                yield run
                run = []
        if run:
            yield run


def solve():
    puzzle = json.loads(DATA.read_text())["LIGHT_UP_PROBLEM_3"]
    height, width = len(puzzle), len(puzzle[0])
    runs = list(segments(puzzle))
    numbers = [(r, c, int(puzzle[r][c])) for r in range(height) for c in range(width) if puzzle[r][c].isdigit()]

    m = gp.Container()
    r = gp.Set(m, "r", records=[f"r{k}" for k in range(height)])
    c = gp.Set(m, "c", records=[f"c{k}" for k in range(width)])
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(len(runs))], description="runs of empty cells")
    empty = gp.Set(m, "empty", domain=[r, c], records=sorted({(f"r{i}", f"c{j}") for run in runs for i, j in run}))
    in_run = gp.Set(
        m,
        "in_run",
        domain=[s, r, c],
        records=[(f"s{k}", f"r{i}", f"c{j}") for k, run in enumerate(runs) for i, j in run],
    )
    number = gp.Parameter(
        m,
        "number",
        domain=[r, c],
        records=[(f"r{i}", f"c{j}", v + 1) for i, j, v in numbers],
        description="bulbs around a black cell, plus one",
    )
    bulb = gp.Variable(m, "bulb", type="binary", domain=[r, c])
    bulb.fx[r, c].where[~empty[r, c]] = 0

    at_number = gp.Equation(m, "at_number", domain=[r, c])
    at_number[r, c].where[number[r, c]] = (
        bulb[r.lag(1), c] + bulb[r.lead(1), c] + bulb[r, c.lag(1)] + bulb[r, c.lead(1)] == number[r, c] - 1
    )
    no_glare = gp.Equation(m, "no_glare", domain=s, description="bulbs do not see each other")
    no_glare[s] = gp.Sum(in_run[s, r, c], bulb[r, c]) <= 1
    r2 = gp.Alias(m, "r2", alias_with=r)
    c2 = gp.Alias(m, "c2", alias_with=c)
    lit = gp.Equation(m, "lit", domain=[r, c], description="every empty cell is lit")
    lit[empty[r, c]] = gp.Sum(s.where[in_run[s, r, c]], gp.Sum(in_run[s, r2, c2], bulb[r2, c2])) >= 1

    model = gp.Model(
        m, "light_up", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum((r, c), bulb[r, c])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
