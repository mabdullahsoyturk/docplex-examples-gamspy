"""Hub-and-spoke trucking with two truck types and timing rules (mp/jupyter/green_truck.ipynb).

The notebook downloads its data from another repository without a licence, so data/trucking.json is a generated
instance with the same layout. The volume rule is kept as upstream: volume leaving a hub is compared with the
volume that arrived early enough, where the departure times are those of the route of the shipment's origin.
"""

import json
from math import ceil, floor
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data"


def solve():
    data = json.loads((DATA / "trucking.json").read_text())
    types = {t["truckType"]: t for t in data["TruckTypes"]}
    spokes = {s["name"]: s for s in data["Spokes"]}
    load = {(r["hub"], r["truckType"]): r["loadTime"] for r in data["LoadTimes"]}
    distance = {(r["spoke"], r["hub"]): r["distance"] for r in data["Routes"]}
    # earliest unloading and latest loading time at the hub, in minutes
    unload, reload = {}, {}
    for (s, h), miles in distance.items():
        for t, info in types.items():
            drive = 60 * miles / info["milesPerHour"]
            unload[s, h, t] = ceil(load[h, t] + spokes[s]["minDepTime"] + drive)
            reload[s, h, t] = floor(spokes[s]["maxArrTime"] - load[h, t] - drive)

    m = gp.Container()
    s = gp.Set(m, "s", records=list(spokes), description="spokes")
    o, d = gp.Alias(m, "o", alias_with=s), gp.Alias(m, "d", alias_with=s)
    h = gp.Set(m, "h", records=[r["name"] for r in data["Hubs"]], description="hubs")
    t = gp.Set(m, "t", records=list(types), description="truck types")
    t1 = gp.Alias(m, "t1", alias_with=t)
    route = gp.Set(m, "route", domain=[s, h], records=list(distance))
    path = gp.Set(m, "path", domain=[o, h, d], description="origin, hub, destination")
    path[o, h, d] = route[o, h] & route[d, h] & (gp.Ord(o) != gp.Ord(d))
    miles = gp.Parameter(m, "miles", domain=[s, h], records=[(*k, v) for k, v in distance.items()])
    capacity = gp.Parameter(m, "capacity", domain=t, records=[(k, v["capacity"]) for k, v in types.items()])
    cost = gp.Parameter(m, "cost", domain=t, records=[(k, v["costPerMile"]) for k, v in types.items()])
    volume = gp.Parameter(
        m,
        "volume",
        domain=[o, d],
        records=[(r["origin"], r["destination"], r["totalVolume"]) for r in data["Shipments"]],
    )
    unloading = gp.Parameter(m, "unloading", domain=[s, h, t], records=[(*k, v) for k, v in unload.items()])
    loading = gp.Parameter(m, "loading", domain=[s, h, t], records=[(*k, v) for k, v in reload.items()])

    trucks = gp.Variable(m, "trucks", type="integer", domain=[s, h, t])
    inbound = gp.Variable(m, "inbound", type="integer", domain=[o, h, d, t], description="volume into the hub")
    outbound = gp.Variable(m, "outbound", type="integer", domain=[o, h, d, t], description="volume out of the hub")
    trucks.up[s, h, t] = data["Parameters"]["maxTrucks"]
    trucks.up[s, h, t].where[unloading[s, h, t] >= loading[s, h, t]] = 0
    inbound.up[o, h, d, t] = data["Parameters"]["maxVolume"]
    outbound.up[o, h, d, t] = data["Parameters"]["maxVolume"]

    fits = gp.Equation(m, "fits", domain=[s, h, t])
    fits[s, h, t].where[route[s, h]] = gp.Sum(path[s, h, d], inbound[s, h, d, t]) <= capacity[t] * trucks[s, h, t]
    flow = gp.Equation(m, "flow", domain=[o, h, d])
    flow[path[o, h, d]] = gp.Sum(t, inbound[o, h, d, t]) == gp.Sum(t, outbound[o, h, d, t])
    ship = gp.Equation(m, "ship", domain=[o, d])
    ship[o, d].where[volume[o, d]] = gp.Sum((h, t), inbound[o, h, d, t].where[path[o, h, d]]) == volume[o, d]
    in_time = gp.Equation(m, "in_time", domain=[s, h, t])
    in_time[s, h, t].where[route[s, h]] = gp.Sum(
        gp.Domain(o, t1).where[path[o, h, s] & (unloading[o, h, t1] <= loading[s, h, t])], inbound[o, h, s, t1]
    ) >= gp.Sum(gp.Domain(o, t1).where[path[o, h, s] & (loading[o, h, t1] <= loading[s, h, t])], outbound[o, h, s, t1])

    model = gp.Model(
        m,
        "truck",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum((route[s, h], t), 2 * miles[s, h] * cost[t] * trucks[s, h, t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=2))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "trucks": int(round(sum(v for *_, v in trucks.toList())))}


if __name__ == "__main__":
    print(solve())
