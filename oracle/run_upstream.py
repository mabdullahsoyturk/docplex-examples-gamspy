"""Run unmodified docplex examples and record what every solve returned.

    python oracle/run_upstream.py <checkout of docplex-examples> <out.jsonl> [name ...]

Each .py file or notebook runs in its own process with `Model.solve` (docplex.mp)
and `CpoModel.solve` (docplex.cp) wrapped so that objective, bound and status are
logged. Three things differ from a plain run:
  * MIP models are solved to a zero gap;
  * MIP models above the 1000 row/column limit of the free CPLEX library are
    written as LP file by docplex and solved with HiGHS;
  * time and fail limits of CP Optimizer searches are replaced by CP_LIMIT seconds.
Names containing `::` select a variant defined in VARIANTS (text patches that give the
reduced instances used by some of the ports).
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LOG = None
CP_LIMIT = float(os.environ.get("CP_LIMIT", "120"))
MIP_LIMIT = float(os.environ.get("MIP_LIMIT", "600"))

# name -> (file, [(old text, new text), ...])
VARIANTS = {}
_variants = Path(__file__).with_name("variants.json")
if _variants.exists():
    VARIANTS = json.loads(_variants.read_text())


def log(**record):
    with open(LOG, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    print(record, flush=True)


def patch_mp(name):
    import highspy
    from docplex.mp.model import Model
    from docplex.mp.solution import SolveSolution

    original = Model.solve

    def highs(model):
        with tempfile.TemporaryDirectory() as folder:
            path = model.export_as_lp(os.path.join(folder, "model.lp"))
            h = highspy.Highs()
            h.silent()
            h.readModel(path)
        h.setOptionValue("threads", 4)
        h.setOptionValue("mip_rel_gap", 0.0)
        h.setOptionValue("mip_abs_gap", 1e-6)
        h.setOptionValue("time_limit", MIP_LIMIT)
        h.run()
        names = [h.getColName(j)[1] for j in range(h.getNumCol())]
        by_name = dict(zip(names, h.getSolution().col_value))
        return h.modelStatusToString(h.getModelStatus()), by_name, h.getInfo().objective_function_value

    def solve(self, *args, **kwargs):
        self.parameters.mip.tolerances.mipgap = 0
        self.parameters.mip.tolerances.absmipgap = 0
        self.parameters.threads = 4
        for parameter in (self.parameters.timelimit, self.parameters.dettimelimit):
            parameter.reset()
        start = time.time()
        if self.number_of_variables <= 1000 and self.number_of_constraints <= 1000:
            kwargs.pop("log_output", None)
            solution = original(self, *args, **kwargs)
            solver, status = "cplex", str(self.solve_status)
            objective = None
            if solution:
                objective = self.objective_value
                if self.has_multi_objective():
                    objective = list(self.multi_objective_values)
        else:
            solver = "highs"
            stages = [None]
            if self.has_multi_objective():
                # lexicographic: solve by decreasing priority, fixing each stage at its optimum
                multi = self._multi_objective
                groups = {}
                for expr, priority, weight in zip(
                    multi.exprs, multi.priorities, multi.weights or [1] * len(multi.exprs)
                ):
                    groups[priority] = groups.get(priority, 0) + weight * expr
                stages = [groups[p] for p in sorted(groups, reverse=True)]
                sense, exprs = self.objective_sense, list(multi.exprs)
                self.clear_multi_objective()
            fixed, objective = [], []
            for stage in stages:
                if stage is not None:
                    self.set_objective(sense, stage)
                status, by_name, value = highs(self)
                objective.append(value)
                if stage is not None:
                    fixed.append(
                        self.add_constraint(stage <= value + 1e-6 if sense.is_minimize() else stage >= value - 1e-6)
                    )
            values = {v: by_name.get(v.lp_name, 0) for v in self.iter_variables()}
            solution = SolveSolution(self, var_value_map=values, obj=objective[-1], solved_by="highs")
            self._set_solution(solution)
            if stages[0] is not None:
                self.remove_constraints(fixed)
                objective = [solution.get_value(e) for e in exprs]
            else:
                objective = objective[0]
        kpis = {}
        if solution:
            try:
                kpis = self.kpis_as_dict()
            except Exception as e:
                kpis = {"error": str(e)}
        log(
            name=name,
            api="mp",
            model=self.name,
            solver=solver,
            status=status,
            objective=objective,
            kpis=kpis,
            variables=self.number_of_variables,
            constraints=self.number_of_constraints,
            seconds=round(time.time() - start, 1),
        )
        return solution

    Model.solve = solve

    from docplex.mp.relaxer import Relaxer

    original_relax = Relaxer.relax

    def relax(self, model, *args, **kwargs):
        solution = original_relax(self, model, *args, **kwargs)
        relaxations = {str(c.name or c): v for c, v in self.iter_relaxations()} if solution else None
        log(
            name=name,
            api="mp",
            model=model.name,
            solver="relaxer",
            status=str(bool(solution)),
            objective=solution and solution.objective_value,
            total_relaxation=self.total_relaxation,
            relaxations=relaxations,
        )
        return solution

    Relaxer.relax = relax


def patch_cp(name):
    from docplex.cp.model import CpoModel

    original = CpoModel.solve

    def solve(self, *args, **kwargs):
        start = time.time()
        for key in ("FailLimit", "trace_log", "execfile", "agent"):
            kwargs.pop(key, None)
        kwargs.update(TimeLimit=CP_LIMIT, Workers=int(os.environ.get("CP_WORKERS", "4")), LogVerbosity="Quiet")
        result = original(self, *args, **kwargs)
        record = {"status": result.get_solve_status(), "objective": None, "bound": None}
        if result:
            record.update(objective=result.get_objective_values(), bound=result.get_objective_bounds())
        log(name=name, api="cp", model=self.get_name(), **record, seconds=round(time.time() - start, 1))
        return result

    CpoModel.solve = solve


# Repairs of cells that cannot run as published: notebook magics, two lines glued together
# after "import builtins", a class that moved inside docplex, a data file read from GitHub.
REPAIRS = [
    (r"(?m)^(\s*)[%!].*$", r"\1pass"),
    (r"(?m)^import pip$", "pass"),
    (r"import builtins(?=[a-z])", "import builtins\n"),
    (r"(, )?convert_dtype=False(, )?", ""),
    (r"urlopen\(data_url\)\.read\(\)(?=\))", "data_url"),
    (r"from docplex\.mp\.basic import Priority", "from docplex.mp.priority import Priority"),
    (
        r"https://github\.com/IBMDecisionOptimization/docplex-examples/blob/master/examples/mp/jupyter/(\S+)\?raw=true",
        r"\1",
    ),
]


def cells(path):
    if path.suffix == ".py":
        return [path.read_text()]
    book = json.loads(path.read_text())
    code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
    for pattern, replacement in REPAIRS:
        code = [re.sub(pattern, replacement, c) for c in code]
    return code


def run(root, name):
    file, patches = VARIANTS.get(name, (name, []))
    path = root / "examples" / file
    patch_mp(name)
    patch_cp(name)
    os.environ["PORT_DATA"] = str(Path(__file__).resolve().parent.parent / "data")
    os.chdir(path.parent)
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path)]
    space = {"__name__": "__main__", "__file__": str(path), "display": lambda *a, **k: None}
    source = cells(path)
    for old, new in patches:
        assert any(old in c for c in source), f"patch does not apply: {old!r}"
        source = [c.replace(old, new) for c in source]
    for n, cell in enumerate(source):
        try:
            exec(compile(cell, f"{path.name}[{n}]", "exec"), space)
        except Exception as e:
            log(name=name, cell=n, error=f"{type(e).__name__}: {e}"[:300])


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        LOG = sys.argv[3]
        run(Path(sys.argv[2]), sys.argv[4])
    else:
        checkout, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
        for item in sys.argv[3:]:
            print("==", item, flush=True)
            env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
            subprocess.run([sys.executable, __file__, "--one", checkout, out, item], env=env, stdout=subprocess.DEVNULL)
