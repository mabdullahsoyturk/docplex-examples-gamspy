"""Generate the instances that replace data the examples download or draw at random.

    python oracle/generate_data.py

The files are frozen in data/; the seeds below reproduce them.
"""

import json
import random
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def trucking(seed=1):
    """Same layout as the trucking.json that green_truck.ipynb downloads (no licence given there)."""
    rng = random.Random(seed)
    hubs, spokes = ["north", "south"], [f"spoke{k}" for k in range(1, 7)]
    trucks = [("large", 800, 16, 40), ("small", 350, 9, 50)]
    od = [(a, b) for a in spokes for b in spokes if a != b]
    return {
        "Parameters": {"maxTrucks": 100, "maxVolume": 5000},
        "Hubs": [{"name": h} for h in hubs],
        "Spokes": [
            {"name": s, "minDepTime": 10 * rng.randint(33, 42), "maxArrTime": 10 * rng.randint(95, 125)} for s in spokes
        ],
        "TruckTypes": [{"truckType": t, "capacity": c, "costPerMile": p, "milesPerHour": v} for t, c, p, v in trucks],
        "LoadTimes": [
            {"hub": h, "truckType": t, "loadTime": 5 * rng.randint(5, 8) + (20 if t == "large" else 0)}
            for h in hubs
            for t, *_ in trucks
        ],
        "Routes": [
            {"spoke": s, "hub": h, "distance": 5 * rng.randint(10, 35)}
            for h in hubs
            for s in spokes
            if (s, h) != ("spoke6", "north")
        ],
        "Shipments": [{"origin": a, "destination": b, "totalVolume": 25 * rng.randint(4, 18)} for a, b in od],
    }


def kmeans(n=20, d=2, seed=1234):
    """The points cp/basic/kmeans.py draws when it is called with n = 20 (the first 20 of its 500 points)."""
    np.random.seed(seed)  # noqa: NPY002
    return {"points": np.random.uniform(0, 1, size=(n, d)).tolist()}  # noqa: NPY002


if __name__ == "__main__":
    (DATA / "kmeans.json").write_text(json.dumps(kmeans(), indent=1))
    instance = trucking()
    body = ",\n".join(
        f'  "{k}": '
        + ("[\n    " + ",\n    ".join(map(json.dumps, v)) + "\n  ]" if isinstance(v, list) else json.dumps(v))
        for k, v in instance.items()
    )
    (DATA / "trucking.json").write_text("{\n" + body + "\n}\n")
