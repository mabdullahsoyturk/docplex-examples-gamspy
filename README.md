# DOcplex examples in GAMSPy

GAMSPy translations of the example models that IBM publishes for DOcplex, the
Python modelling API of CPLEX and CP Optimizer: the mathematical programming
examples in `examples/mp` and the constraint programming examples in
`examples/cp`, scripts as well as notebooks. There is one port per problem, also
where the originals solve the same problem in several files.

Translated from
[IBMDecisionOptimization/docplex-examples](https://github.com/IBMDecisionOptimization/docplex-examples)
at commit `06257af242274e2a08eccab9b15d55d8f938133d`. This is an independent
adaptation, not affiliated with or endorsed by IBM.

## Usage

```sh
uv sync
uv run python models/mp/modeling/diet.py   # run one model
uv run pytest -n 4                         # compare every model with its reference value
```

All models run with the solvers bundled with GAMSPy, mostly CPLEX. Many of them
are larger than the GAMSPy demo limits and need a full or academic license. A
single model takes between a few seconds and about two minutes.

## CP Optimizer models

GAMSPy has no interval variables or global constraints, so the models in
`models/cp` are mixed-integer programs:

- `all_diff`, `element`, `pack`: assignment binaries
- `no_overlap`: order binaries with big-M constraints, or a time-indexed model
- `cumulative`, calendars and state functions: time-indexed models
- setup times between task types: counts of type changes that form an Eulerian path
- identical houses: starts are counted per task instead of per house

Seven instances are smaller than the original because the MIP, and often also
the free edition of CP Optimizer, does not prove optimality in about two minutes:

- plant_location: 40 of 90 customers
- kmeans: 20 points in 3 clusters instead of 500 in 5
- house_building_state: 2 of 5 houses
- flow_shop: 7 of 20 jobs
- job_shop_flexible: 8 of 20 jobs
- scheduling_tuto: 4 of 5 houses
- squaring_square: 11 squares in a 13 x 13 square instead of 21 in 112 x 112

The docstrings give the details. In `models/mp` one instance is smaller:
`callbacks/incumbent_callback` uses 9 instead of 11 rows, because 11 take several
minutes.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected_mp.json` and `oracle/expected_cp.json`. The kind of
reference is listed in the table below:

- **executed**: obtained by running the original code. `oracle/run_upstream.py`
  runs scripts and notebooks with the free CPLEX and CP Optimizer libraries. Models
  above the CPLEX size limit are exported by DOcplex and solved with HiGHS. Small
  text patches (`oracle/variants.json`) select reduced instances or repair cells
  that no longer run.
- **published**: value printed in the original text or a saved notebook output.
- **derived**: computed without GAMSPy by `oracle/derived_mp.py` (SciPy) or
  `oracle/derived_cp.py` (OR-Tools CP-SAT or enumeration), where no proven
  original value is available.

```sh
uv run --group oracle python oracle/run_upstream.py <checkout> results.jsonl mp/modeling/diet.py
uv run --group oracle python oracle/derived_cp.py cvrptw
```

Where a model has several optimal solutions, only the objective is compared.
Solutions of pure feasibility problems are checked in plain Python by the model.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [cp/basic/color](models/cp/basic/color.py) | Colouring a map of six countries with four colours (cp/basic/color.py). | `examples/cp/basic/color.py` | executed |
| [cp/basic/cutting_stock_with_flexible_length](models/cp/basic/cutting_stock_with_flexible_length.py) | Two-stage cutting stock with flexible piece lengths (cp/basic/Cutting_stock_with_flexible_length.py). | `examples/cp/basic/Cutting_stock_with_flexible_length.py` | derived |
| [cp/basic/cvrptw](models/cp/basic/cvrptw.py) | Vehicle routing with time windows, Solomon C101 with 25 customers (cp/basic/cvrptw.py). | `examples/cp/basic/cvrptw.py` | derived |
| [cp/basic/facility](models/cp/basic/facility.py) | Capacitated warehouse location with single sourcing (cp/basic/facility.py). | `examples/cp/basic/facility.py` | executed |
| [cp/basic/golomb_ruler](models/cp/basic/golomb_ruler.py) | Shortest Golomb rulers, and all of order 7 (cp/basic/golomb_ruler.py, golomb_ruler_all_solutions.py). | `examples/cp/basic/golomb_ruler.py` | executed |
| [cp/basic/hitori](models/cp/basic/hitori.py) | Hitori puzzles: blacken cells so that no value is repeated in a line (cp/basic/hitori.py). | `examples/cp/basic/hitori.py` | derived |
| [cp/basic/house_building](models/cp/basic/house_building.py) | Building five houses with skilled workers (cp/basic/house_building.py). | `examples/cp/basic/house_building.py` | executed |
| [cp/basic/kmeans](models/cp/basic/kmeans.py) | K-means clustering of random points with an optimality proof (cp/basic/kmeans.py). | `examples/cp/basic/kmeans.py` | derived |
| [cp/basic/latin_cube](models/cp/basic/latin_cube.py) | Latin cube of order 4: every axis-parallel slice is a diagonal Latin square (cp/basic/latin_cube.py). | `examples/cp/basic/latin_cube.py` | executed |
| [cp/basic/latin_square](models/cp/basic/latin_square.py) | Latin square of order 16 with different values on both diagonals (cp/basic/latin_square.py). | `examples/cp/basic/latin_square.py` | executed |
| [cp/basic/light_up](models/cp/basic/light_up.py) | Light Up puzzle with as few bulbs as possible (cp/basic/light_up.py). | `examples/cp/basic/light_up.py` | executed |
| [cp/basic/linear_peg_solitaire](models/cp/basic/linear_peg_solitaire.py) | Linear peg solitaire: swap six red and six blue pegs in 48 moves (cp/basic/linear_peg_solitaire.py). | `examples/cp/basic/linear_peg_solitaire.py` | derived |
| [cp/basic/n_queen](models/cp/basic/n_queen.py) | Eight queens (cp/basic/n_queen.py, cp/jupyter/n_queen.ipynb). | `examples/cp/basic/n_queen.py` | executed |
| [cp/basic/plant_location](models/cp/basic/plant_location.py) | Capacitated plant location with single sourcing (cp/basic/plant_location_with_*.py). | `examples/cp/basic/plant_location_with_kpis.py` | derived |
| [cp/basic/steelmill](models/cp/basic/steelmill.py) | Steel mill slab design: orders to slabs with least loss (cp/basic/steelmill.py, cp/jupyter/SteelMill.ipynb). | `examples/cp/basic/steelmill.py` | executed |
| [cp/basic/sudoku](models/cp/basic/sudoku.py) | Sudoku (cp/basic/sudoku.py, cp/jupyter/sudoku.ipynb). | `examples/cp/basic/sudoku.py` | derived |
| [cp/basic/trimloss](models/cp/basic/trimloss.py) | Trim loss: choose at most six cutting patterns and their use (cp/basic/trimloss.py). | `examples/cp/basic/trimloss.py` | executed |
| [cp/basic/truck_fleet](models/cp/basic/truck_fleet.py) | Truck loading with configurable containers (cp/basic/truck_fleet.py, cp/jupyter/truck_fleet.ipynb). | `examples/cp/basic/truck_fleet.py` | derived |
| [cp/basic/vietnamese_problem](models/cp/basic/vietnamese_problem.py) | Digit puzzle posed to Vietnamese pupils (cp/basic/vietnamese_problem.py). | `examples/cp/basic/vietnamese_problem.py` | executed |
| [cp/jupyter/scheduling_tuto](models/cp/jupyter/scheduling_tuto.py) | Houses at different sites: travel times, weighted tardiness and house length (cp/jupyter/scheduling_tuto.ipynb). | `examples/cp/jupyter/scheduling_tuto.ipynb` | executed |
| [cp/jupyter/sports_scheduling](models/cp/jupyter/sports_scheduling.py) | Sports league schedule with the matches of a division late in the season (cp/jupyter/sports_scheduling.ipynb). | `examples/cp/jupyter/sports_scheduling.ipynb` | derived |
| [cp/visu/flow_shop](models/cp/visu/flow_shop.py) | Flow shop where every machine may have its own job order (cp/visu/flow_shop.py). | `examples/cp/visu/flow_shop.py` | derived |
| [cp/visu/flow_shop_permutation](models/cp/visu/flow_shop_permutation.py) | Permutation flow shop: 20 jobs in the same order on 5 machines (cp/visu/flow_shop_permutation.py). | `examples/cp/visu/flow_shop_permutation.py` | executed |
| [cp/visu/house_building_basic](models/cp/visu/house_building_basic.py) | Building one house: tasks with precedences only (cp/visu/house_building_basic.py). | `examples/cp/visu/house_building_basic.py` | executed |
| [cp/visu/house_building_calendar](models/cp/visu/house_building_calendar.py) | Five houses built by two workers with days off (cp/visu/house_building_calendar.py). | `examples/cp/visu/house_building_calendar.py` | executed |
| [cp/visu/house_building_cumul](models/cp/visu/house_building_cumul.py) | Five houses with three workers and five payments (cp/visu/house_building_cumul.py). | `examples/cp/visu/house_building_cumul.py` | published |
| [cp/visu/house_building_optional](models/cp/visu/house_building_optional.py) | Houses with skilled workers and a deadline (cp/visu/house_building_optional.py). | `examples/cp/visu/house_building_optional.py` | published |
| [cp/visu/house_building_state](models/cp/visu/house_building_state.py) | Houses with clean and dirty tasks and two workers (cp/visu/house_building_state.py). | `examples/cp/visu/house_building_state.py` | derived |
| [cp/visu/house_building_time](models/cp/visu/house_building_time.py) | Building one house with earliness and tardiness costs (cp/visu/house_building_time.py). | `examples/cp/visu/house_building_time.py` | executed |
| [cp/visu/job_shop_basic](models/cp/visu/job_shop_basic.py) | Classical job shop, instance ft06 (cp/visu/job_shop_basic.py). | `examples/cp/visu/job_shop_basic.py` | executed |
| [cp/visu/job_shop_flexible](models/cp/visu/job_shop_flexible.py) | Flexible job shop: every operation chooses a machine (cp/visu/job_shop_flexible.py). | `examples/cp/visu/job_shop_flexible.py` | derived |
| [cp/visu/job_shop_stochastic](models/cp/visu/job_shop_stochastic.py) | Job shop with one job order per machine for all scenarios (cp/visu/job_shop_stochastic.py). | `examples/cp/visu/job_shop_stochastic.py` | published |
| [cp/visu/open_shop](models/cp/visu/open_shop.py) | Open shop: operations of a job in any order (cp/visu/open_shop.py). | `examples/cp/visu/open_shop.py` | executed |
| [cp/visu/rcpsp](models/cp/visu/rcpsp.py) | Resource-constrained project scheduling (cp/visu/rcpsp.py). | `examples/cp/visu/rcpsp.py` | executed |
| [cp/visu/rcpsp_multi_mode](models/cp/visu/rcpsp_multi_mode.py) | Project scheduling with several modes per task (cp/visu/rcpsp_multi_mode.py and rcpsp_multi_mode_json.py). | `examples/cp/visu/rcpsp_multi_mode.py` | executed |
| [cp/visu/setup_costs](models/cp/visu/setup_costs.py) | Fewest long setups when 50 tasks of 10 types go to two machines (cp/visu/setup_costs.py). | `examples/cp/visu/setup_costs.py` | executed |
| [cp/visu/setup_times](models/cp/visu/setup_times.py) | Makespan of 50 tasks on two machines with sequence dependent setup times (cp/visu/setup_times.py). | `examples/cp/visu/setup_times.py` | derived |
| [cp/visu/squaring_square](models/cp/visu/squaring_square.py) | Tiling a square with smaller squares (cp/visu/squaring_square.py). | `examples/cp/visu/squaring_square.py` | executed |
| [mp/callbacks/branch_callback](models/mp/callbacks/branch_callback.py) | Densest stable pattern of the Game of Life on a 6 x 6 board (mp/callbacks/branch_callback.py). | `examples/mp/callbacks/branch_callback.py` | executed |
| [mp/callbacks/cut_callback](models/mp/callbacks/cut_callback.py) | Facility supply with cut and lazy constraint generation (mp/callbacks/cut_callback.py, lazy_callback.py). | `examples/mp/callbacks/cut_callback.py` | executed |
| [mp/callbacks/heuristic_callback](models/mp/callbacks/heuristic_callback.py) | Capacitated facility location with single sourcing (mp/callbacks/heuristic_callback.py, data/location.lp). | `examples/mp/callbacks/heuristic_callback.py` | executed |
| [mp/callbacks/incumbent_callback](models/mp/callbacks/incumbent_callback.py) | Largest set of points in a triangular grid without equilateral triangles (mp/callbacks/incumbent_callback.py). | `examples/mp/callbacks/incumbent_callback.py` | executed |
| [mp/jupyter/benders_decomposition](models/mp/jupyter/benders_decomposition.py) | Fixed-charge assignment solved directly and by Benders decomposition (mp/jupyter/Benders_decomposition.ipynb). | `examples/mp/jupyter/Benders_decomposition.ipynb` | executed |
| [mp/jupyter/boxes](models/mp/jupyter/boxes.py) | Assignment of 15 objects to 15 boxes with logical side constraints (mp/jupyter/boxes.ipynb). | `examples/mp/jupyter/boxes.ipynb` | executed |
| [mp/jupyter/chicago_coffee_shops](models/mp/jupyter/chicago_coffee_shops.py) | Five coffee shops close to the libraries of Chicago, a p-median problem (mp/jupyter/chicago_coffee_shops.ipynb). | `examples/mp/jupyter/chicago_coffee_shops.ipynb` | executed |
| [mp/jupyter/efficient](models/mp/jupyter/efficient.py) | Covering model used as a benchmark for model building (mp/jupyter/efficient.ipynb). | `examples/mp/jupyter/efficient.ipynb` | executed |
| [mp/jupyter/green_truck](models/mp/jupyter/green_truck.py) | Hub-and-spoke trucking with two truck types and timing rules (mp/jupyter/green_truck.ipynb). | `examples/mp/jupyter/green_truck.ipynb` | executed |
| [mp/jupyter/incremental_modeling](models/mp/jupyter/incremental_modeling.py) | Telephone production changed step by step, ending with a relaxation (mp/jupyter/incremental_modeling.ipynb). | `examples/mp/jupyter/incremental_modeling.ipynb` | executed |
| [mp/jupyter/infeasible](models/mp/jupyter/infeasible.py) | Repairing infeasible models with elastic constraints (mp/jupyter/infeasible.ipynb). | `examples/mp/jupyter/infeasible.ipynb` | executed |
| [mp/jupyter/logical_cts](models/mp/jupyter/logical_cts.py) | Nine small models with logical constraints (mp/jupyter/logical_cts.ipynb). | `examples/mp/jupyter/logical_cts.ipynb` | executed |
| [mp/jupyter/marketing_campaign](models/mp/jupyter/marketing_campaign.py) | Best offers for a marketing campaign with limited budget (mp/jupyter/marketing_campaign.ipynb). | `examples/mp/jupyter/marketing_campaign.ipynb` | executed |
| [mp/jupyter/mining_pandas](models/mp/jupyter/mining_pandas.py) | Five-year mining plan with royalties and blending, then with forced stops (mp/jupyter/mining_pandas.ipynb). | `examples/mp/jupyter/mining_pandas.ipynb` | executed |
| [mp/jupyter/nurses_pandas](models/mp/jupyter/nurses_pandas.py) | Nurse scheduling from the Excel workbook: salary cost, then fairness (mp/jupyter/nurses_pandas.ipynb). | `examples/mp/jupyter/nurses_pandas.ipynb` | executed |
| [mp/jupyter/oil_blending](models/mp/jupyter/oil_blending.py) | Oil blending with advertising that raises the demand (mp/jupyter/oil_blending.ipynb). | `examples/mp/jupyter/oil_blending.ipynb` | executed |
| [mp/jupyter/sktrans/increasing_sequence](models/mp/jupyter/sktrans/increasing_sequence.py) | Smallest increasing integer sequence as an LP (mp/jupyter/sktrans/transformers.ipynb). | `examples/mp/jupyter/sktrans/transformers.ipynb` | derived |
| [mp/jupyter/tutorials/linear_programming](models/mp/jupyter/tutorials/linear_programming.py) | Telephone production LP with overtime and marginal values (mp/jupyter/tutorials/Linear_Programming.ipynb). | `examples/mp/jupyter/tutorials/Linear_Programming.ipynb` | executed |
| [mp/jupyter/tutorials/portfolio](models/mp/jupyter/tutorials/portfolio.py) | Mean-variance portfolio and its efficient frontier (mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb). | `examples/mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb` | executed |
| [mp/jupyter/tutorials/telephone_integer](models/mp/jupyter/tutorials/telephone_integer.py) | Telephone production with whole units and a machine choice (mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb). | `examples/mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb` | executed |
| [mp/jupyter/tutorials/transportation](models/mp/jupyter/tutorials/transportation.py) | Small transportation problem (mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb). | `examples/mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb` | derived |
| [mp/jupyter/ucp_pandas](models/mp/jupyter/ucp_pandas.py) | Unit commitment with ramping, up/down times and a CO2 trade-off (mp/jupyter/ucp_pandas.ipynb). | `examples/mp/jupyter/ucp_pandas.ipynb` | executed |
| [mp/modeling/diet](models/mp/modeling/diet.py) | Diet problem, integer and continuous, and its cost-maximising variant (mp/modeling/diet.py). | `examples/mp/modeling/diet.py` | executed |
| [mp/modeling/nurses](models/mp/modeling/nurses.py) | Nurse scheduling with a blended and with a ranked objective (mp/modeling/nurses.py, nurses_multiobj.py). | `examples/mp/modeling/nurses.py` | executed |
| [mp/modeling/production](models/mp/modeling/production.py) | Pasta production with inside and outside production (mp/modeling/production.py). | `examples/mp/modeling/production.py` | executed |
| [mp/modeling/sailcopw](models/mp/modeling/sailcopw.py) | Boat production planning with a piecewise linear production cost (mp/modeling/sailcopw.py). | `examples/mp/modeling/sailcopw.py` | executed |
| [mp/modeling/sport_scheduling](models/mp/modeling/sport_scheduling.py) | Season schedule of a league with two divisions (mp/modeling/sport_scheduling.py). | `examples/mp/modeling/sport_scheduling.py` | executed |
| [mp/workflow/cutstock](models/mp/workflow/cutstock.py) | Cutting stock by column generation (mp/workflow/cutstock.py). | `examples/mp/workflow/cutstock.py` | executed |
| [mp/workflow/lagrangian_relaxation](models/mp/workflow/lagrangian_relaxation.py) | Generalized assignment problem and its Lagrangian relaxation (mp/workflow/lagrangian_relaxation.py). | `examples/mp/workflow/lagrangian_relaxation.py` | executed |
| [mp/workflow/load_balancing](models/mp/workflow/load_balancing.py) | Assignment of cloud users to servers with three ranked goals (mp/workflow/load_balancing.py). | `examples/mp/workflow/load_balancing.py` | executed |

## Which original files a port covers

The table names the main source. These ports cover further files:

| Port | Also covers |
|---|---|
| mp/modeling/sport_scheduling | `mp/jupyter/sports_scheduling.ipynb`, model of `mp/workflow/populate.py` |
| mp/modeling/production | `mp/jupyter/pasta_production.ipynb` |
| mp/modeling/diet | `mp/jupyter/sktrans/transformers.ipynb`, `mp/jupyter/sparktrans/*.ipynb` |
| mp/modeling/nurses | `mp/modeling/nurses_multiobj.py`, `mp/jupyter/nurses_scheduling.ipynb` |
| mp/jupyter/nurses_pandas | `mp/jupyter/nurses_pandas-multi_objective.ipynb` |
| mp/workflow/load_balancing | `mp/jupyter/load_balancing.ipynb` |
| mp/workflow/lagrangian_relaxation | `mp/jupyter/lagrangian_relaxation.ipynb` |
| mp/callbacks/branch_callback | `mp/jupyter/lifegame.ipynb` |
| mp/callbacks/cut_callback | `mp/callbacks/lazy_callback.py` |
| mp/callbacks/incumbent_callback | model of `mp/jupyter/progress.ipynb` |
| mp/jupyter/tutorials/{telephone_integer, transportation, portfolio} | `mp/jupyter/tutorials/Beyond_Linear_Programming.ipynb` |
| cp/basic/golomb_ruler | `cp/basic/golomb_ruler_all_solutions.py`, model of `golomb_ruler_with_propagate.py` and `golomb_ruler_with_refine_conflicts.py`, `cp/jupyter/golomb_ruler.ipynb` |
| cp/basic/plant_location | model of `cp/basic/plant_location_with_*.py` and `cp/visu/plant_location_with_solver_listener.py` |
| cp/basic/{n_queen, steelmill, sudoku, truck_fleet} | `cp/jupyter/{n_queen, SteelMill, sudoku, truck_fleet}.ipynb` |
| cp/visu/house_building_optional | `cp/jupyter/house_building.ipynb` |
| cp/visu/rcpsp_multi_mode | `cp/visu/rcpsp_multi_mode_json.py` |
| cp/visu/squaring_square | `cp/jupyter/sched_square.ipynb` |
| cp/visu/house_building_{basic, time, calendar, cumul, optional, state} | the other chapters of `cp/jupyter/scheduling_tuto.ipynb` |

## Not translated

- `cp/basic/shapes_with_blackboxes.py`: the objective is a black box function
  that computes distances between arbitrary shapes with Shapely; there is no
  algebraic form.
- `cp/basic/sched_jobshop_blackbox.py`: the average makespan is simulated in a
  black box function. `cp/visu/job_shop_stochastic` solves the same kind of
  problem with explicit scenarios.
- Parts that show the API or the solver rather than a model: branching, heuristic
  and lazy constraint callbacks as such (the models are ported and solved directly
  or with a cut loop), progress listeners, the solution pool (`populate.py`),
  conflict refiner, `propagate`, KPIs, CP starting points, the scikit-learn and
  Spark wrappers, the build-time measurements in `efficient.ipynb`, and the plot
  of a piecewise linear function in `Beyond_Linear_Programming.ipynb`.

## Data

The files in `data/` were extracted or copied from the original repository by
`oracle/prepare_data.py`, with these exceptions:

- `trucking.json` is generated (`oracle/generate_data.py`, seed 1). The notebook
  `green_truck.ipynb` downloads its instance from another repository without a licence.
- `kmeans.json` holds the first 20 random points of `kmeans.py` (seed 1234).
- `chicago_libraries.json` comes from the City of Chicago Data Portal; see [NOTICE](NOTICE).

## Observations about the originals

The ports follow the code. Where the code looks unintended, this is noted here:

- `cp/visu/setup_times.py` uses the durations of machine 1 also for machine 2.
- `cp/visu/house_building_cumul.py` passes release dates but does not use them.
- `cp/visu/house_building_calendar.py` builds `forbid_start` and `forbid_end`
  expressions without adding them to the model.
- `cp/visu/job_shop_flexible.py` links the operations of a job in reverse order.
- Both `sports_scheduling.ipynb` notebooks compare 0-based team numbers with
  1-based limits, so the divisions have six and four teams; the CP version also
  rewards late matches between divisions instead of within them.
- `cp/basic/trimloss.py` says six pieces per pattern in the text and uses five.
- In `Beyond_Linear_Programming.ipynb` the transportation objective lost its
  indices and is always 0; the port minimises the intended cost.
- `cut_callback.py` fails with `use_cuts=False`.
- The reduced instance in `nurses_scheduling.ipynb` is infeasible, so the
  relaxed problem is solved, as in the notebook.
- The `nurses_data.xls` that the notebooks download differs from the one behind
  their saved outputs.

## License

Apache License 2.0, as the original; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
The models were rewritten for GAMSPy.
