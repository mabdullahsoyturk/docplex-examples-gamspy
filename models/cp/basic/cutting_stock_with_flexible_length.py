"""Two-stage cutting stock with flexible piece lengths (cp/basic/Cutting_stock_with_flexible_length.py).

Three stocks are cut into levels of a common length and the levels into pieces. The products "pieces times level
length" are linearised exactly by counting the pieces in unary. As upstream, lengths are multiples of 0.01.
Data: generate_instance(3, 3, 5), i.e. numpy default_rng seed 3.
"""

import gamspy as gp
import numpy as np

STOCK_LENGTH = 194
STOCK_WIDTH = [105, 110, 114]
ORDER_WIDTH = [27, 52, 54, 43, 21]
ORDER_LENGTH = [(33, 43), (47, 54), (40, 49), (36, 57), (31, 59)]
ORDER_AREA = [(891, 2322), (4888, 8424), (4320, 5292), (3096, 4902), (651, 2478)]
LEVELS = STOCK_LENGTH // min(low for low, _ in ORDER_LENGTH) + 1
PRECISION = 100


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{q}" for q in range(len(ORDER_WIDTH))], description="orders")
    j = gp.Set(m, "j", records=[f"j{q}" for q in range(LEVELS)], description="levels")
    k = gp.Set(m, "k", records=[f"k{q}" for q in range(len(STOCK_WIDTH))], description="stocks")
    n = gp.Set(m, "n", records=range(1, 6), description="number of pieces")
    stock_width = gp.Parameter(m, "stock_width", domain=k, records=np.array(STOCK_WIDTH))
    width = gp.Parameter(m, "width", domain=i, records=np.array(ORDER_WIDTH))
    min_length = gp.Parameter(m, "min_length", domain=i, records=np.array([q for q, _ in ORDER_LENGTH]))
    max_length = gp.Parameter(m, "max_length", domain=i, records=np.array([q for _, q in ORDER_LENGTH]))
    min_area = gp.Parameter(m, "min_area", domain=i, records=np.array([q for q, _ in ORDER_AREA]))
    max_area = gp.Parameter(m, "max_area", domain=i, records=np.array([q for _, q in ORDER_AREA]))
    shortest = min(q for q, _ in ORDER_LENGTH)
    longest = max(q for _, q in ORDER_LENGTH)

    piece = gp.Variable(m, "piece", type="binary", domain=[i, j, k, n], description="at least n pieces of order i")
    cut_length = gp.Variable(m, "cut_length", type="positive", domain=[i, j, k, n], description="length of piece n")
    length = gp.Variable(m, "length", type="integer", domain=[j, k], description="level length in 1/100")
    in_use = gp.Variable(m, "in_use", type="binary", domain=[j, k], description="level has a positive length")
    stock = gp.Variable(m, "stock", type="binary", domain=k, description="stock is cut")
    length.up[j, k] = longest * PRECISION
    # more pieces do not fit side by side or exceed the largest area of the order
    piece.fx[i, j, k, n].where[
        (n.val * width[i] > stock_width[k]) | (n.val * width[i] * min_length[i] > max_area[i])
    ] = 0

    more = gp.Equation(m, "more", domain=[i, j, k, n])
    more[i, j, k, n].where[gp.Ord(n) > 1] = piece[i, j, k, n] <= piece[i, j, k, n.lag(1)]
    side_by_side = gp.Equation(m, "side_by_side", domain=[j, k])
    side_by_side[j, k] = gp.Sum((i, n), width[i] * piece[i, j, k, n]) <= stock_width[k] * stock[k]
    stock_length = gp.Equation(m, "stock_length", domain=k)
    stock_length[k] = gp.Sum(j, length[j, k]) <= PRECISION * STOCK_LENGTH * stock[k]
    level_low = gp.Equation(m, "level_low", domain=[j, k])
    level_low[j, k] = length[j, k] >= shortest * PRECISION * in_use[j, k]
    level_high = gp.Equation(m, "level_high", domain=[j, k])
    level_high[j, k] = length[j, k] <= longest * PRECISION * in_use[j, k]
    level_order = gp.Equation(m, "level_order", domain=[j, k])
    level_order[j, k].where[gp.Ord(j) > 1] = length[j, k] <= length[j.lag(1), k]

    # cut_length = level length if the piece exists, otherwise 0; an existing piece respects the order's lengths
    piece_low = gp.Equation(m, "piece_low", domain=[i, j, k, n])
    piece_low[i, j, k, n] = cut_length[i, j, k, n] >= min_length[i] * piece[i, j, k, n]
    piece_high = gp.Equation(m, "piece_high", domain=[i, j, k, n])
    piece_high[i, j, k, n] = cut_length[i, j, k, n] <= max_length[i] * piece[i, j, k, n]
    at_most_level = gp.Equation(m, "at_most_level", domain=[i, j, k, n])
    at_most_level[i, j, k, n] = cut_length[i, j, k, n] <= length[j, k] / PRECISION
    at_least_level = gp.Equation(m, "at_least_level", domain=[i, j, k, n])
    at_least_level[i, j, k, n] = cut_length[i, j, k, n] >= length[j, k] / PRECISION - longest * (1 - piece[i, j, k, n])
    area = width[i] * gp.Sum((j, k, n), cut_length[i, j, k, n])
    enough = gp.Equation(m, "enough", domain=i)
    enough[i] = area >= min_area[i]
    not_too_much = gp.Equation(m, "not_too_much", domain=i)
    not_too_much[i] = area <= max_area[i]

    model = gp.Model(
        m,
        "cutting_stock",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=STOCK_LENGTH * gp.Sum(k, stock_width[k] * stock[k])
        - gp.Sum((i, j, k, n), width[i] * cut_length[i, j, k, n]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0.01, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    return {"objective": model.objective_value, "stocks_used": round(stock.toDense().sum())}


if __name__ == "__main__":
    print(solve())
