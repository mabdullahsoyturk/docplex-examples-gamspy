"""K-means clustering of random points with an optimality proof (cp/basic/kmeans.py).

Upstream improves 500 points in 5 clusters with a local search for ten seconds. The size is an argument of the
script; 20 points in 3 clusters are used here, which can be solved to optimality. The model is a convex MIQCP: the
deviation of a point from the centre of its cluster is bounded by a rotated cone with the assignment binary.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "kmeans.json"


def solve(n_points=20, n_clusters=3):
    points = json.loads(DATA.read_text())["points"][:n_points]
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"p{q}" for q in range(n_points)], description="points")
    k = gp.Set(m, "k", records=[f"k{q}" for q in range(n_clusters)], description="clusters")
    d = gp.Set(m, "d", records=["d0", "d1"], description="dimensions")
    coordinate = gp.Parameter(m, "coordinate", domain=[i, d], records=points_records(points))

    member = gp.Variable(m, "member", type="binary", domain=[i, k], description="point i is in cluster k")
    centre = gp.Variable(m, "centre", type="positive", domain=[k, d])
    deviation = gp.Variable(m, "deviation", domain=[i, k, d], description="point minus centre, 0 if not a member")
    distance = gp.Variable(m, "distance", type="positive", domain=[i, k], description="squared distance")
    centre.up[k, d] = 1
    # symmetry: point q can only open cluster q or an earlier one
    member.fx[i, k].where[gp.Ord(k) > gp.Ord(i)] = 0

    one_cluster = gp.Equation(m, "one_cluster", domain=i)
    one_cluster[i] = gp.Sum(k, member[i, k]) == 1
    low = gp.Equation(m, "low", domain=[i, k, d])
    low[i, k, d] = deviation[i, k, d] >= coordinate[i, d] - centre[k, d] - (1 - member[i, k])
    high = gp.Equation(m, "high", domain=[i, k, d])
    high[i, k, d] = deviation[i, k, d] <= coordinate[i, d] - centre[k, d] + (1 - member[i, k])
    zero_low = gp.Equation(m, "zero_low", domain=[i, k, d])
    zero_low[i, k, d] = deviation[i, k, d] >= -member[i, k]
    zero_high = gp.Equation(m, "zero_high", domain=[i, k, d])
    zero_high[i, k, d] = deviation[i, k, d] <= member[i, k]
    centroid = gp.Equation(m, "centroid", domain=[k, d], description="implied: the centre is the mean")
    centroid[k, d] = gp.Sum(i, deviation[i, k, d]) == 0
    cone = gp.Equation(m, "cone", domain=[i, k])
    cone[i, k] = gp.Sum(d, gp.math.sqr(deviation[i, k, d])) <= distance[i, k] * member[i, k]

    model = gp.Model(
        m, "kmeans", equations=m.getEquations(), problem="MIQCP", sense="min", objective=gp.Sum((i, k), distance[i, k])
    )
    model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=1e-6, threads=4, time_limit=600))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    cluster = {q.i: q.k for q in member.records.itertuples() if q.level > 0.5}
    return {
        "objective": model.objective_value,
        "sizes": sorted(list(cluster.values()).count(label) for label in k.toList()),
    }


def points_records(points):
    return [(f"p{q}", f"d{n}", value) for q, point in enumerate(points) for n, value in enumerate(point)]


if __name__ == "__main__":
    print(solve())
