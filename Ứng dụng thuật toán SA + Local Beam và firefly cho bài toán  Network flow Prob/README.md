# Maximum Network Flow: SA + Local Beam vs Firefly

Problem: given a directed graph where every edge has a CAPACITY, push as many
units as possible from the source s (node 0) to the target t (node n-1).
No demand, no costs. Only capacities limit the flow.

Run the window:   `python -m pip install -r requirements.txt` (installs simpleai too)  then  `python main.py`
Run text demo:    `python demo_cli.py`

## Which file does what (read in this order)

| # | File | What it contains |
|---|------|------------------|
| 1 | `models.py`    | `Network` (the map) and `Result` (an answer) |
| 2 | `generator.py` | makes a random map |
| 3 | `exact.py`     | exact answer key (Edmonds-Karp) |
| 4 | `paths.py`     | list of candidate s->t paths |
| 5 | `problem.py`   | plan (`alloc`), fitness function, neighbor, decode |
| 6 | `sa_beam.py`   | SA + Local Beam combined, **built on the `simpleai` library** |
| 6b| `sa_beam_scratch.py` | the same algorithm written fully by hand (backup / comparison) |
| 7 | `firefly.py`   | Firefly algorithm |
| 8 | `benchmark.py` | repeated runs, gap, hit rate |
| 9 | `gui.py`, `main.py` | the window (no algorithm logic) |

## Key ideas

* Plan = `alloc`: how many units go on each candidate path (total NOT fixed).
* Fitness (lower is better) = 2 * overload - total_flow.
  Sending more flow lowers it; overloading an edge raises it.
* Neighbor = move units between two paths, add units to a path, or remove units.
* Firefly position = one decimal in [0,1] per path; `decode` fills paths in the
  order of their position value without ever exceeding the spare capacity.

## How simpleai is used (sa_beam.py)

simpleai has `beam` and `simulated_annealing` separately, but no combination.
Both call the same driver `simpleai.search.local._local_search(problem, expander)`.
We give it our own expander:

    library : SearchProblem, search nodes, the beam queue, the main loop
    ours    : MaxFlowSearch (the problem), sa_beam_expander (SA filter + shared pool)
