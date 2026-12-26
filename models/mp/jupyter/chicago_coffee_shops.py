"""Five coffee shops close to the libraries of Chicago, a p-median problem (mp/jupyter/chicago_coffee_shops.ipynb).

The notebook downloads the library list; data/chicago_libraries.json holds a frozen copy. Distances are
great-circle miles on a sphere of radius 6371.009 km, as in geopy.
"""

import json
from math import atan2, cos, hypot, radians, sin
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data"
NB_SHOPS = 5
EARTH_MILES = 6371.009 / 1.609344


def great_circle(p, q):
    lat1, lon1, lat2, lon2 = map(radians, (*p, *q))
    dlon = lon2 - lon1
    y = hypot(cos(lat2) * sin(dlon), cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon))
    return EARTH_MILES * atan2(y, sin(lat1) * sin(lat2) + cos(lat1) * cos(lat2) * cos(dlon))


def solve():
    rows = json.loads((DATA / "chicago_libraries.json").read_text())["libraries"]
    points = {f"p{n}": (lat, lon) for n, (_, lat, lon) in enumerate(rows)}
    m = gp.Container()
    lib = gp.Set(m, "lib", records=list(points), description="libraries")
    shop = gp.Alias(m, "shop", alias_with=lib)
    distance = gp.Parameter(
        m,
        "distance",
        domain=[lib, lib],
        records=[(a, b, great_circle(p, q)) for a, p in points.items() for b, q in points.items()],
    )
    is_open = gp.Variable(m, "is_open", type="binary", domain=lib)
    link = gp.Variable(m, "link", type="binary", domain=[lib, lib])

    to_open = gp.Equation(m, "to_open", domain=[lib, lib])
    to_open[shop, lib] = link[shop, lib] <= is_open[shop]
    one_shop = gp.Equation(m, "one_shop", domain=lib)
    one_shop[lib] = gp.Sum(shop, link[shop, lib]) == 1
    count = gp.Equation(m, "count")
    count[...] = gp.Sum(shop, is_open[shop]) == NB_SHOPS

    model = gp.Model(
        m,
        "coffee_shops",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum((shop, lib), distance[shop, lib] * link[shop, lib]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
    assert model.status == gp.ModelStatus.OptimalGlobal
    chosen = [rows[int(k[1:])][0] for k, v in is_open.toList() if v > 0.5]
    return {"objective": model.objective_value, "shops": sorted(chosen)}


if __name__ == "__main__":
    print(solve())
