"""Extract the instance data of docplex examples into data/.

    python oracle/prepare_data.py <checkout of docplex-examples>

Tables that are literals in the upstream code are read with `ast` (the code is not executed),
the nurses workbook is read with pandas, instance files are copied unchanged.
"""

import ast
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

EXAMPLES = Path(sys.argv[1]) / "examples"
DATA = Path(__file__).resolve().parent.parent / "data"


def literals(file, names):
    path = EXAMPLES / file
    source = path.read_text()
    if path.suffix == ".ipynb":
        cells = [c for c in json.loads(source)["cells"] if c["cell_type"] == "code"]
        source = "\n".join("".join(c["source"]) for c in cells if any(f"{n} =" in "".join(c["source"]) for n in names))
    env = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            env[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(env)
    assert not missing, (file, missing)
    return env


def dump(name, value):
    def lines(v):
        if (
            isinstance(v, (list, tuple))
            and len(v) > 12
            or isinstance(v, (list, tuple))
            and v
            and isinstance(v[0], (list, tuple))
        ):
            return "[\n    " + ",\n    ".join(json.dumps(x) for x in v) + "\n  ]"
        return json.dumps(v)

    body = ",\n".join(f'  "{k}": {lines(v)}' for k, v in value.items())
    (DATA / name).write_text("{\n" + body + "\n}\n")


NURSE_TABLES = [
    "NURSES",
    "SHIFTS",
    "NURSE_SKILLS",
    "VACATIONS",
    "NURSE_ASSOCIATIONS",
    "NURSE_INCOMPATIBILITIES",
    "SKILL_REQUIREMENTS",
]
dump("nurses.json", literals("mp/modeling/nurses.py", NURSE_TABLES))

book = pd.read_excel(EXAMPLES / "mp/jupyter/nurses_data.xls", sheet_name=None)
dump("nurses_xls.json", {name: table.values.tolist() for name, table in book.items()})
dump("benders_costs.json", literals("mp/jupyter/Benders_decomposition.ipynb", ["Costs"]))
dump("ucp_demand.json", literals("mp/jupyter/ucp_pandas.ipynb", ["raw_demand"]))
dump("load_balancing.json", literals("mp/workflow/load_balancing.py", ["SERVERS", "USERS"]))
dump(
    "setup_times.json",
    literals("cp/visu/setup_times.py", ["SETUP_M1", "SETUP_M2", "TASK_TYPE", "TASK_DUR_M1", "TASK_DUR_M2"]),
)
dump("setup_costs.json", literals("cp/visu/setup_costs.py", ["SETUP_M1", "SETUP_M2", "TASK_DURATION", "TASK_TYPE"]))
dump(
    "light_up.json",
    literals("cp/basic/light_up.py", ["LIGHT_UP_PROBLEM_1", "LIGHT_UP_PROBLEM_2", "LIGHT_UP_PROBLEM_3"]),
)
dump("hitori.json", literals("cp/basic/hitori.py", [f"HITORI_PROBLEM_{n}" for n in range(4)]))
dump(
    "truck_fleet.json",
    literals(
        "cp/basic/truck_fleet.py",
        ["TRUCK_CONFIGURATIONS", "CUSTOMER_ORDERS", "CONFIGURATION_TRANSITION_COST", "ALLOWED_CONTAINER_CONFIGS"],
    ),
)

for file in [
    "cp/basic/data/cvrptw_C101_25.data", "cp/basic/data/plant_location.data", "cp/visu/data/jobshop_ft06.data",
    "cp/visu/data/openshop_default.data", "cp/visu/data/flowshop_default.data", "cp/visu/data/rcpsp_default.data",
    "cp/visu/data/rcpspmm_default.json", "cp/visu/data/jobshopflex_tiny.data", "cp/visu/data/jobshopflex_default.data",
    "cp/visu/data/stochastic_jobshop_default.data",
]:  # fmt: skip
    shutil.copy(EXAMPLES / file, DATA)
