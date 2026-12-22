# Student 1 hand-off: model + Value Iteration

Run: `python -m gridworld.value_iteration` from the repository root. It prints values and policies for the 4 cases and writes `results/vi_results.json`.

## What you can import
```python
from gridworld.environment import make_grid, transitions, bellman_backup, greedy_policy, is_terminal, ACTIONS, GAMMA
from gridworld.value_iteration import value_iteration
```
- `make_grid(r1, r2)` -> 5x5 list of rewards. R1 is at (0,0), R2 is at (0,4).
- `is_terminal(r, c)` -> True for (0,0) and (0,4).
- `transitions(r, c, a)` -> list of `(prob, (nr, nc))`. 0.7 intended, 0.1 for each other direction, wall = stay. At a terminal, Exit (X) returns an empty list because the episode ends.
- `bellman_backup(grid, V, r, c, a)` -> R(r,c) + 0.95 * sum(p * V[next]). The reward is collected when leaving.
- `greedy_policy(grid, V)` -> 5x5 grid of 'U','D','L','R', with 'X' on terminals.
- `value_iteration(grid)` -> `(V, iterations)`. Terminal values are fixed at R1/R2. Stops when the max change is < 1e-6.

Coordinates are (row, col) with row 0 at the top. Actions are 'U','D','L','R'.

## results/vi_results.json
A list of 4 entries: `{R1, R2, iterations, values (5x5), policy (5x5)}`.
