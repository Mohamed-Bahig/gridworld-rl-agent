# gridworld-rl-agent
A stochastic 5×5 GridWorld MDP solver using Value Iteration and Policy Iteration, with policy visualization and performance analysis.

## Setup and run

From the repository root:

```sh
python -m pip install -r requirements.txt
python main.py
```

This runs both algorithms, simulates all four optimal policies (10,000 episodes each), and saves the value heatmaps with policy arrows.

You can run the parts separately:

```sh
python -m gridworld.value_iteration
python -m gridworld.policy_iteration
python -m gridworld.simulator
python -m gridworld.visualization
```

Direct script execution also works:

```sh
python gridworld/value_iteration.py
python gridworld/policy_iteration.py
python gridworld/simulator.py
python gridworld/visualization.py
```

Run Value Iteration before the other modules because they use its saved results. The simulation starts at (4, 2), uses seed 42, and stops after terminal Exit or 500 actions. The Exit action counts as a step and collects the terminal reward. A timeout means Exit was not taken before the limit.

## Results and report

- `results/vi_results.json` and `results/pi_results.json` hold the algorithms' results.
- `results/simulation_results.json` holds the simulation statistics and the comparison to the Value Iteration estimate.
- `results/figures/` contains the four annotated heatmaps. Each uses its own labeled color scale.
- `report/report.pdf` is the final report; `report/report.md` is its editable text.
- `report/bonus_section.md` is the supplied Policy Iteration write-up.
- `NOTES_for_S2_S3.md` documents the shared model API.

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests check transitions, rewards, convergence, all four cases, random seeds, simulation and figures. Stated simulation statistics use the fixed random seed.
