"""Reference values for docplex.cp examples without a proven CP Optimizer result.

    python oracle/derived_cp.py [name ...]

Written from the upstream scripts with OR-Tools CP-SAT (or plain enumeration), without GAMSPy. The free CP Optimizer
rejects some of these instances (search space above 2^1000) or stops with a gap.
"""

import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
from ortools.sat.python import cp_model

DATA = Path(__file__).resolve().parent.parent / "data"


def run(model, limit=600):
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 4
    solver.parameters.max_time_in_seconds = limit
    status = solver.solve(model)
    return solver, solver.status_name(status)


def linear_peg_solitaire(pegs=6):
    """Breadth-first search over the positions; every solution has the same number of moves."""
    start = "R" * pegs + "." + "B" * pegs
    depth, queue = {start: 0}, deque([start])
    while queue:
        s = queue.popleft()
        hole = s.index(".")
        for origin, colour in ((hole - 1, "R"), (hole - 2, "R"), (hole + 1, "B"), (hole + 2, "B")):
            if 0 <= origin < len(s) and s[origin] == colour:
                q = list(s)
                q[hole], q[origin] = colour, "."
                q = "".join(q)
                if q not in depth:
                    depth[q] = depth[s] + 1
                    queue.append(q)
    return {"moves": depth[start[::-1]], "final": start[::-1]}


def unique(model, cells):
    """Solve twice, the second time without the first solution."""
    solver, status = run(model)
    values = {key: solver.value(var) for key, var in cells.items()}
    model.add_bool_or(var.negated() if values[key] else var for key, var in cells.items())
    return values, status, run(model)[1]


def hitori(name):
    grid = json.loads((DATA / "hitori.json").read_text())[name]
    n = len(grid)
    m = cp_model.CpModel()
    cells = [(r, c) for r in range(n) for c in range(n)]
    black = {q: m.new_bool_var(f"b{q}") for q in cells}
    neighbours = {(r, c): [q for q in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if q in black] for r, c in cells}
    for q in cells:
        for p in neighbours[q]:
            m.add_bool_or(black[q].negated(), black[p].negated())
        m.add_bool_or(black[p].negated() for p in neighbours[q])
    for line in [[(r, c) for c in range(n)] for r in range(n)] + [[(r, c) for r in range(n)] for c in range(n)]:
        for value in {grid[r][c] for r, c in line}:
            m.add_at_most_one(black[r, c].negated() for r, c in line if grid[r][c] == value)
    # white cells connected: circuit-free arborescence from the first white cell of the top left pair
    depth = {q: m.new_int_var(0, n * n, f"d{q}") for q in cells}
    for q in cells:
        if q in ((0, 0), (0, 1)):
            m.add(depth[q] == 0)
            continue
        parents = [m.new_bool_var(f"p{q}{p}") for p in neighbours[q]]
        m.add_exactly_one([*parents, black[q]])
        for var, p in zip(parents, neighbours[q]):
            m.add_implication(var, black[p].negated())
            m.add(depth[q] >= depth[p] + 1).only_enforce_if(var)
    values, status, second = unique(m, black)
    return {
        "status": status,
        "other_solution": second,
        "grid": ["".join("X" if values[r, c] else "." for c in range(n)) for r in range(n)],
    }


def sudoku():
    problems = [
        [
            "070000049",
            "000400000",
            "403507008",
            "007250400",
            "000000800",
            "004030592",
            "618000005",
            "090100030",
            "005000007",
        ],
        [
            "000006000",
            "059000008",
            "200008000",
            "045000000",
            "003000000",
            "006003054",
            "000325006",
            "000000000",
            "000000000",
        ],
    ]
    result = []
    for clues in problems:
        m = cp_model.CpModel()
        x = {(r, c, v): m.new_bool_var("") for r in range(9) for c in range(9) for v in range(1, 10)}
        for a in range(9):
            for b in range(9):
                m.add_exactly_one(x[a, b, v] for v in range(1, 10))
                m.add_exactly_one(x[a, c, b + 1] for c in range(9))
                m.add_exactly_one(x[r, a, b + 1] for r in range(9))
                m.add_exactly_one(x[a // 3 * 3 + q // 3, a % 3 * 3 + q % 3, b + 1] for q in range(9))
                if clues[a][b] != "0":
                    m.add(x[a, b, int(clues[a][b])] == 1)
        values, status, second = unique(m, x)
        rows = ["".join(str(v) for c in range(9) for v in range(1, 10) if values[r, c, v]) for r in range(9)]
        result.append({"status": status, "other_solution": second, "grid": rows})
    return result


def plant_location(n_customers):
    values = np.array((DATA / "plant_location.data").read_text().split(), dtype=int)
    customers, plants = values[:2]
    cost, demand, fixed, capacity = np.split(values[2:], np.cumsum([customers * plants, customers, plants]))
    cost = cost.reshape(customers, plants)
    m = cp_model.CpModel()
    x = [[m.new_bool_var("") for _ in range(plants)] for _ in range(n_customers)]
    y = [m.new_bool_var("") for _ in range(plants)]
    for c in range(n_customers):
        m.add_exactly_one(x[c])
        for p in range(plants):
            m.add_implication(x[c][p], y[p])
    for p in range(plants):
        m.add(sum(int(demand[c]) * x[c][p] for c in range(n_customers)) <= int(capacity[p]) * y[p])
    m.minimize(
        sum(int(fixed[p]) * y[p] for p in range(plants))
        + sum(int(cost[c, p]) * x[c][p] for c in range(n_customers) for p in range(plants))
    )
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value}


def cvrptw():
    lines = [q.split() for q in (DATA / "cvrptw_C101_25.data").read_text().splitlines()]
    trucks, capacity = map(int, next(q for q in lines if len(q) == 2 and q[0].isdigit()))
    rows = [tuple(map(int, q)) for q in lines if len(q) == 7 and q[0].isdigit()]
    n = len(rows)
    dist = [[math.floor(10 * math.hypot(a[1] - b[1], a[2] - b[2])) for b in rows] for a in rows]
    m = cp_model.CpModel()
    arc = {(i, j): m.new_bool_var("") for i in range(n) for j in range(n) if i != j}
    start = [m.new_int_var(10 * q[4], 10 * q[5], "") for q in rows]
    load = [m.new_int_var(q[3], capacity, "") for q in rows]
    m.add_multiple_circuit([(i, j, var) for (i, j), var in arc.items()])
    m.add(sum(arc[0, j] for j in range(1, n)) <= trucks)
    for (i, j), var in arc.items():
        leave = 10 * rows[i][6] + dist[i][j] + (start[i] if i else 0)
        if j:
            m.add(start[j] >= leave).only_enforce_if(var)
            if i:
                m.add(load[j] >= load[i] + rows[j][3]).only_enforce_if(var)
        else:
            m.add(leave <= 10 * rows[0][5]).only_enforce_if(var)
    m.minimize(sum(dist[i][j] * var for (i, j), var in arc.items()))
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value / 10}


def truck_fleet():
    """Same variables as upstream: 15 deliveries in sequence with explicit configurations."""
    data = json.loads((DATA / "truck_fleet.json").read_text())
    configs, orders = data["TRUCK_CONFIGURATIONS"], data["CUSTOMER_ORDERS"]
    n, k_range = 15, range(len(configs))
    m = cp_model.CpModel()
    config = [[m.new_bool_var("") for _ in k_range] for _ in range(n)]
    where = [[m.new_bool_var("") for _ in range(n)] for _ in orders]
    customer = [[m.new_bool_var("") for _ in range(3)] for _ in range(n)]
    busy = [m.new_bool_var("") for _ in range(n)]
    for i in range(n):
        m.add_exactly_one(config[i])
        m.add_exactly_one(customer[i])
        m.add(
            sum(q[1] * where[o][i] for o, q in enumerate(orders)) <= sum(configs[k][0] * config[i][k] for k in k_range)
        )
        m.add_max_equality(busy[i], [where[o][i] for o in range(len(orders))])
    for o, (cust, _, product) in enumerate(orders):
        m.add_exactly_one(where[o])
        for i in range(n):
            m.add_implication(where[o][i], customer[i][cust])
            m.add_bool_or(config[i][k] for k in data["ALLOWED_CONTAINER_CONFIGS"][product]).only_enforce_if(where[o][i])
    cost = []
    for i in range(1, n):
        m.add_implication(busy[i], busy[i - 1])
        for k in k_range:
            m.add(config[i][k] == config[i - 1][k]).only_enforce_if(busy[i].negated())
        change = m.new_int_var(0, 1000, "")
        m.add_allowed_assignments(
            [sum(k * config[i - 1][k] for k in k_range), sum(k * config[i][k] for k in k_range), change],
            data["CONFIGURATION_TRANSITION_COST"],
        )
        cost.append(change)
        for k in k_range:  # a configuration that was left does not come back
            for later in range(i + 1, n):
                m.add_bool_or(config[i - 1][k].negated(), config[i][k], config[later][k].negated())
    for i in range(n):
        for k in k_range:
            both = m.new_bool_var("")
            m.add_bool_or(both, config[i][k].negated(), busy[i].negated())
            cost.append(configs[k][1] * both)
    m.minimize(100 * sum(cost) + sum(busy))
    solver, status = run(m)
    return {
        "status": status,
        "objective": int(solver.objective_value) // 100,
        "deliveries": int(solver.objective_value) % 100,
    }


def kmeans(n_points=20):
    """Best split into three clusters by enumeration of all subsets, cheapest first cluster first."""
    points = np.array(json.loads((DATA / "kmeans.json").read_text())["points"][:n_points])
    size = 1 << n_points
    count, first, square = np.zeros(size), np.zeros((size, 2)), np.zeros(size)
    for i, p in enumerate(points):
        block, below = slice(1 << i, 2 << i), slice(0, 1 << i)
        count[block] = count[below] + 1
        first[block] = first[below] + p
        square[block] = square[below] + p @ p
    count[0] = 1
    spread = square - (first**2).sum(axis=1) / count
    best = math.inf
    for s in np.argsort(spread):
        if spread[s] >= best / 3:  # one of the three clusters costs at most a third
            break
        rest = (size - 1) ^ int(s)
        subsets = np.zeros(1, dtype=np.int64)
        for b in range(n_points):
            if rest >> b & 1:
                subsets = np.concatenate([subsets, subsets | (1 << b)])
        best = min(best, spread[s] + float((spread[subsets] + spread[rest ^ subsets]).min()))
    return {"objective": best}


def cutting_stock():
    """Same variables as upstream with lengths in 1/100."""
    widths, stock_widths, stock_length, levels = [27, 52, 54, 43, 21], [105, 110, 114], 194, 7
    lengths = [(33, 43), (47, 54), (40, 49), (36, 57), (31, 59)]
    areas = [(891, 2322), (4888, 8424), (4320, 5292), (3096, 4902), (651, 2478)]
    m = cp_model.CpModel()
    produced, opened = [[] for _ in widths], []
    for w in stock_widths:
        opened.append(m.new_bool_var(""))
        ys = []
        for _ in range(levels):
            y = m.new_int_var_from_domain(cp_model.Domain.from_intervals([[0, 0], [3100, 5900]]), "")
            ys.append(y)
            xs = [m.new_int_var(0, w // q, "") for q in widths]
            m.add(sum(q * x for q, x in zip(widths, xs)) <= w * opened[-1])
            for i, x in enumerate(xs):
                cut = m.new_bool_var("")
                m.add(x == 0).only_enforce_if(cut.negated())
                m.add_linear_constraint(y, 100 * lengths[i][0], 100 * lengths[i][1]).only_enforce_if(cut)
                area = m.new_int_var(0, 100 * areas[i][1] // widths[i], "")
                m.add_multiplication_equality(area, [x, y])
                produced[i].append(area)
        for a, b in zip(ys, ys[1:]):
            m.add(a >= b)
        m.add(sum(ys) <= 100 * stock_length * opened[-1])
    for i, (low, high) in enumerate(areas):
        m.add_linear_constraint(widths[i] * sum(produced[i]), 100 * low, 100 * high)
    m.minimize(
        100 * stock_length * sum(w * o for w, o in zip(stock_widths, opened))
        - sum(q * sum(p) for q, p in zip(widths, produced))
    )
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value / 100}


HOUSE = {
    "masonry": 35, "carpentry": 15, "plumbing": 40, "ceiling": 15, "roofing": 5,
    "painting": 10, "windows": 5, "facade": 10, "garden": 5, "moving": 5,
}  # fmt: skip
HOUSE_ORDER = [
    ("masonry", "carpentry"), ("masonry", "plumbing"), ("masonry", "ceiling"), ("carpentry", "roofing"),
    ("ceiling", "painting"), ("roofing", "windows"), ("roofing", "facade"), ("plumbing", "facade"),
    ("roofing", "garden"), ("plumbing", "garden"), ("windows", "moving"), ("facade", "moving"),
    ("garden", "moving"), ("painting", "moving"),
]  # fmt: skip


def house_intervals(m, releases, horizon):
    start = {(h, t): m.new_int_var(r, horizon, "") for h, r in enumerate(releases) for t in HOUSE}
    tasks = {(h, t): m.new_interval_var(var, HOUSE[t], var + HOUSE[t], "") for (h, t), var in start.items()}
    for h in range(len(releases)):
        for a, b in HOUSE_ORDER:
            m.add(start[h, b] >= start[h, a] + HOUSE[a])
    return start, tasks


def house_building_state(releases):
    m = cp_model.CpModel()
    start, tasks = house_intervals(m, releases, 600)
    m.add_cumulative(tasks.values(), [1] * len(tasks), 2)
    for h in range(len(releases)):
        for a in ("plumbing", "ceiling", "painting"):
            for b in ("masonry", "carpentry", "roofing", "windows"):
                order = m.new_bool_var("")
                m.add(start[h, b] >= start[h, a] + HOUSE[a]).only_enforce_if(order)
                m.add(start[h, a] >= start[h, b] + HOUSE[b] + 1).only_enforce_if(order.negated())
    end = m.new_int_var(0, 700, "")
    m.add_max_equality(end, [start[h, "moving"] + 5 for h in range(len(releases))])
    m.minimize(end)
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value, "bound": solver.best_objective_bound}


def setup_times():
    """Sequence of tasks per machine as a circuit through a dummy node."""
    data = json.loads((DATA / "setup_times.json").read_text())
    types, durations = data["TASK_TYPE"], data["TASK_DUR_M1"]
    n = len(types)
    m = cp_model.CpModel()
    end = m.new_int_var(0, 10000, "")
    on = [[m.new_bool_var("") for _ in range(n)] for _ in range(2)]
    for i in range(n):
        m.add_exactly_one(on[0][i], on[1][i])
    for k, setup in enumerate((data["SETUP_M1"], data["SETUP_M2"])):
        arcs, cost = [], []
        for i in range(n):
            arcs += [(n, i, m.new_bool_var("")), (i, n, m.new_bool_var("")), (i, i, on[k][i].negated())]
            for j in range(n):
                if i != j and setup[types[i]][types[j]] >= 0:
                    var = m.new_bool_var("")
                    arcs.append((i, j, var))
                    cost.append(setup[types[i]][types[j]] * var)
        m.add_circuit(arcs)
        m.add(end >= sum(d * var for d, var in zip(durations, on[k])) + sum(cost))
    m.minimize(end)
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value, "bound": solver.best_objective_bound}


def job_shop_flexible(n_jobs):
    lines = [
        list(map(int, q.split())) for q in (DATA / "jobshopflex_default.data").read_text().splitlines() if q.split()
    ]
    m = cp_model.CpModel()
    end, machines = m.new_int_var(0, 5000, ""), {}
    for line in lines[1 : n_jobs + 1]:
        numbers, previous = iter(line), 0
        for _ in range(next(numbers)):
            start, stop, chosen = m.new_int_var(0, 5000, ""), m.new_int_var(0, 5000, ""), []
            for _ in range(next(numbers)):
                k, d = next(numbers), next(numbers)
                chosen.append(m.new_bool_var(""))
                machines.setdefault(k, []).append(m.new_optional_interval_var(start, d, stop, chosen[-1], ""))
            m.add_exactly_one(chosen)
            m.add(start >= previous)
            previous = stop
        m.add(end >= previous)
    for tasks in machines.values():
        m.add_no_overlap(tasks)
    m.minimize(end)
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value}


def flow_shop(n_jobs):
    values = np.array((DATA / "flowshop_default.data").read_text().split(), dtype=int)
    durations = values[2:].reshape(values[:2])[:n_jobs]
    m = cp_model.CpModel()
    end = m.new_int_var(0, 5000, "")
    start = [[m.new_int_var(0, 5000, "") for _ in row] for row in durations]
    for row, var in zip(durations, start):
        for k in range(1, len(row)):
            m.add(var[k] >= var[k - 1] + row[k - 1])
        m.add(end >= var[-1] + row[-1])
    for k in range(durations.shape[1]):
        m.add_no_overlap(m.new_fixed_size_interval_var(start[j][k], int(durations[j, k]), "") for j in range(n_jobs))
    m.minimize(end)
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value}


def sports_scheduling():
    """Matches of the notebook with its own (off by one) division test."""
    teams, weeks = range(10), range(1, 19)
    intra = {(a, b): (a <= 5) == (b <= 5) for a in teams for b in teams if a < b}
    m = cp_model.CpModel()
    plays = {(a, b, w): m.new_bool_var("") for a, b in intra for w in weeks}
    for a, b in intra:
        m.add(sum(plays[a, b, w] for w in weeks) == 2)
    for t in teams:
        for w in weeks:
            m.add_exactly_one(plays[a, b, w] for a, b in intra if t in (a, b))
    m.add(2 * sum(plays[a, b, w] for (a, b), same in intra.items() for w in range(1, 9) if same) >= 6)
    m.maximize(2 * sum(w * plays[a, b, w] for (a, b), same in intra.items() for w in weeks if not same))
    solver, status = run(m)
    return {"status": status, "objective": solver.objective_value}


JOBS = {
    "linear_peg_solitaire": linear_peg_solitaire,
    "hitori_2": lambda: hitori("HITORI_PROBLEM_2"),
    "hitori_3": lambda: hitori("HITORI_PROBLEM_3"),
    "sudoku": sudoku,
    "plant_location": lambda: plant_location(40),
    "cvrptw": cvrptw,
    "truck_fleet": truck_fleet,
    "kmeans": kmeans,
    "cutting_stock": cutting_stock,
    "house_building_state": lambda: house_building_state((31, 0)),
    "setup_times": setup_times,
    "job_shop_flexible": lambda: job_shop_flexible(8),
    "flow_shop": lambda: flow_shop(7),
    "sports_scheduling": sports_scheduling,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or JOBS:
        print(name, json.dumps(JOBS[name](), default=float), flush=True)
