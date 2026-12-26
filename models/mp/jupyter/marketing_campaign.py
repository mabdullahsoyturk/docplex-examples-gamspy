"""Best offers for a marketing campaign with limited budget (mp/jupyter/marketing_campaign.ipynb)."""

import gamspy as gp

PRODUCTS = {"Savings": (200, 0.2), "Mortgage": (300, 0.5), "Pension": (400, 0.3)}  # value, share of the offers
CHANNELS = {"gift": (20, 0.20), "newsletter": (15, 0.05), "seminar": (23, 0.30)}  # cost, success factor
BUDGET = 500
# customer, first product, confidence, second product, confidence
OFFERS = [
    (139987, "Pension", 0.13221, "Mortgage", 0.10675),
    (140030, "Savings", 0.95678, "Pension", 0.84446),
    (140089, "Savings", 0.95678, "Pension", 0.80233),
    (140097, "Pension", 0.13221, "Mortgage", 0.10675),
    (139068, "Pension", 0.80506, "Savings", 0.28391),
    (139154, "Pension", 0.13221, "Mortgage", 0.10675),
    (139158, "Pension", 0.13221, "Mortgage", 0.10675),
    (139169, "Pension", 0.13221, "Mortgage", 0.10675),
    (139220, "Pension", 0.13221, "Mortgage", 0.10675),
    (139261, "Pension", 0.13221, "Mortgage", 0.10675),
    (139416, "Pension", 0.13221, "Mortgage", 0.10675),
    (139422, "Pension", 0.13221, "Mortgage", 0.10675),
    (139532, "Savings", 0.95676, "Mortgage", 0.82269),
    (139549, "Savings", 0.16428, "Pension", 0.13221),
    (139560, "Savings", 0.95678, "Pension", 0.86779),
    (139577, "Pension", 0.13225, "Mortgage", 0.10675),
    (139580, "Pension", 0.13221, "Mortgage", 0.10675),
    (139636, "Pension", 0.13221, "Mortgage", 0.10675),
    (139647, "Savings", 0.28934, "Pension", 0.13221),
    (139649, "Pension", 0.13221, "Mortgage", 0.10675),
    (139665, "Savings", 0.95675, "Pension", 0.27248),
    (139667, "Pension", 0.13221, "Mortgage", 0.10675),
    (139696, "Savings", 0.16188, "Pension", 0.13221),
    (139752, "Pension", 0.13221, "Mortgage", 0.10675),
    (139832, "Savings", 0.95678, "Pension", 0.83426),
    (139859, "Savings", 0.95678, "Pension", 0.75925),
    (139881, "Pension", 0.13221, "Mortgage", 0.10675),
]


def solve():
    m = gp.Container()
    o = gp.Set(m, "o", records=[row[0] for row in OFFERS], description="customers")
    p = gp.Set(m, "p", records=list(PRODUCTS))
    c = gp.Set(m, "c", records=list(CHANNELS))
    value = gp.Parameter(m, "value", domain=p, records=[(k, v) for k, (v, _) in PRODUCTS.items()])
    share = gp.Parameter(m, "share", domain=p, records=[(k, s) for k, (_, s) in PRODUCTS.items()])
    cost = gp.Parameter(m, "cost", domain=c, records=[(k, v) for k, (v, _) in CHANNELS.items()])
    factor = gp.Parameter(m, "factor", domain=c, records=[(k, f) for k, (_, f) in CHANNELS.items()])
    confidence = gp.Parameter(
        m,
        "confidence",
        domain=[o, p],
        records=[rec for row in OFFERS for rec in ((row[0], row[1], row[2]), (row[0], row[3], row[4]))],
    )
    x = gp.Variable(m, "x", type="binary", domain=[o, p, c], description="customer is offered a product by a channel")
    total_offers = gp.Variable(m, "total_offers", type="positive")

    one_offer = gp.Equation(m, "one_offer", domain=o)
    one_offer[o] = gp.Sum((p, c), x[o, p, c]) <= 1
    count = gp.Equation(m, "count")
    count[...] = total_offers == gp.Sum((o, p, c), x[o, p, c])
    mix = gp.Equation(m, "mix", domain=p)
    mix[p] = gp.Sum((o, c), x[o, p, c]) <= share[p] * total_offers
    budget = gp.Equation(m, "budget")
    spent = gp.Sum((o, p, c), cost[c] * x[o, p, c])
    budget[...] = spent <= BUDGET

    model = gp.Model(
        m,
        "marketing_campaign",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum((o, p, c), factor[c] * value[p] * confidence[o, p] * x[o, p, c]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=1))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "offers": total_offers.toValue(), "spent": float(spent.toValue())}


if __name__ == "__main__":
    print(solve())
