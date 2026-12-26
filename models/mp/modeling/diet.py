"""Diet problem, integer and continuous, and its cost-maximising variant (mp/modeling/diet.py).

The script buys whole units. The scikit-learn and Spark transformer notebooks solve the continuous
version; the Spark notebook also drops the nutrient minimums and maximises the cost.
"""

import gamspy as gp

FOODS = [
    ("Roasted Chicken", 0.84, 10),
    ("Spaghetti W/ Sauce", 0.78, 10),
    ("Tomato,Red,Ripe,Raw", 0.27, 10),
    ("Apple,Raw,W/Skin", 0.24, 10),
    ("Grapes", 0.32, 10),
    ("Chocolate Chip Cookies", 0.03, 10),
    ("Lowfat Milk", 0.23, 10),
    ("Raisin Brn", 0.34, 10),
    ("Hotdog", 0.31, 10),
]
NUTRIENTS = [
    ("Calories", 2000, 2500),
    ("Calcium", 800, 1600),
    ("Iron", 10, 30),
    ("Vit_A", 5000, 50000),
    ("Dietary_Fiber", 25, 100),
    ("Carbohydrates", 0, 300),
    ("Protein", 50, 100),
]
CONTENT = [
    (277.4, 21.9, 1.8, 77.4, 0, 0, 42.2),
    (358.2, 80.2, 2.3, 3055.2, 11.6, 58.3, 8.2),
    (25.8, 6.2, 0.6, 766.3, 1.4, 5.7, 1),
    (81.4, 9.7, 0.2, 73.1, 3.7, 21, 0.3),
    (15.1, 3.4, 0.1, 24, 0.2, 4.1, 0.2),
    (78.1, 6.2, 0.4, 101.8, 0, 9.3, 0.9),
    (121.2, 296.7, 0.1, 500.2, 0, 11.7, 8.1),
    (115.1, 12.9, 16.8, 1250.2, 4, 27.9, 4),
    (242.1, 23.5, 2.3, 0, 0, 18, 10.4),
]


def solve():
    m = gp.Container()
    f = gp.Set(m, "f", records=[row[0] for row in FOODS], description="foods")
    n = gp.Set(m, "n", records=[row[0] for row in NUTRIENTS], description="nutrients")
    cost = gp.Parameter(m, "cost", domain=f, records=[(food, c) for food, c, _ in FOODS])
    qmax = gp.Parameter(m, "qmax", domain=f, records=[(food, u) for food, _, u in FOODS])
    low = gp.Parameter(m, "low", domain=n, records=[(name, lo) for name, lo, _ in NUTRIENTS])
    high = gp.Parameter(m, "high", domain=n, records=[(name, hi) for name, _, hi in NUTRIENTS])
    content = gp.Parameter(
        m,
        "content",
        domain=[f, n],
        records=[(food[0], nut[0], v) for food, row in zip(FOODS, CONTENT) for nut, v in zip(NUTRIENTS, row)],
    )

    qty = gp.Variable(m, "qty", type="integer", domain=f)
    qty.up[f] = qmax[f]
    amount = gp.Sum(f, content[f, n] * qty[f])
    at_least = gp.Equation(m, "at_least", domain=n)
    at_least[n] = amount >= low[n]
    at_most = gp.Equation(m, "at_most", domain=n)
    at_most[n] = amount <= high[n]
    total_cost = gp.Sum(f, cost[f] * qty[f])

    diet = gp.Model(m, "diet", equations=[at_least, at_most], problem="MIP", sense="min", objective=total_cost)
    diet.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert diet.status == gp.ModelStatus.OptimalGlobal
    result = {"objective": diet.objective_value, "quantities": dict(qty.toList())}

    # continuous versions of the transformer notebooks: relax the integrality
    lp = gp.Model(m, "diet_lp", equations=[at_least, at_most], problem="RMIP", sense="min", objective=total_cost)
    lp.solve()
    assert lp.status == gp.ModelStatus.OptimalGlobal
    result["continuous"] = lp.objective_value

    richest = gp.Model(m, "richest", equations=[at_most], problem="RMIP", sense="max", objective=total_cost)
    richest.solve()
    assert richest.status == gp.ModelStatus.OptimalGlobal
    result["max_cost"] = richest.objective_value
    return result


if __name__ == "__main__":
    print(solve())
