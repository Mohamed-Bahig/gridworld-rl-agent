import json
import random
from statistics import mean, stdev
from math import sqrt

if not __package__:
    from _script import script_package
    __package__ = script_package()

from .environment import GAMMA, ROWS, COLS, make_grid, is_terminal, transitions
from .value_iteration import RESULTS_DIR, load_vi_results

EPISODES = 10_000
MAX_STEPS = 500
START_STATE = (4, 2)
SEED = 42


def make_policy_transitions(policy):
    # Precompute the possible moves for this policy so each episode can reuse them.
    return {
        (r, c): transitions(r, c, policy[r][c])
        for r in range(ROWS)
        for c in range(COLS)
        if not is_terminal(r, c)
    }


def sample_next_state(outcomes, rng):
    roll = rng.random()
    total = 0.0
    for probability, state in outcomes:
        total += probability
        if roll < total:
            return state
    return outcomes[-1][1]


def simulate_episode(grid, policy_transitions, rng, start=START_STATE, max_steps=MAX_STEPS):
    r, c = start
    total_return = 0.0
    discount = 1.0

    for step in range(1, max_steps + 1):
        # Every action collects the reward of the state it leaves.
        total_return += discount * grid[r][c]
        if is_terminal(r, c):
            terminal = 'R1' if c == 0 else 'R2'
            return total_return, step, terminal

        r, c = sample_next_state(policy_transitions[(r, c)], rng)
        discount *= GAMMA

    return total_return, max_steps, 'timeout'


def simulate_policy(grid, policy, episodes=EPISODES, start=START_STATE,
                    max_steps=MAX_STEPS, seed=SEED):
    if episodes < 1 or max_steps < 1:
        raise ValueError('Episodes and maximum steps must be positive.')
    rng = random.Random(seed)
    policy_transitions = make_policy_transitions(policy)
    returns = []
    steps = []
    counts = {'R1': 0, 'R2': 0, 'timeout': 0}

    for _ in range(episodes):
        reward, step_count, outcome = simulate_episode(
            grid, policy_transitions, rng, start, max_steps
        )
        returns.append(reward)
        steps.append(step_count)
        counts[outcome] += 1

    return {
        'episodes': episodes,
        'start_state': list(start),
        'max_steps': max_steps,
        'seed': seed,
        'average_return': mean(returns),
        'return_standard_error': stdev(returns) / sqrt(episodes) if episodes > 1 else 0.0,
        'average_steps': mean(steps),
        'outcome_counts': counts,
        'outcome_percentages': {name: 100 * count / episodes for name, count in counts.items()},
    }


def main():
    results = []
    for case in load_vi_results():
        r1, r2 = case['R1'], case['R2']
        grid = make_grid(r1, r2)
        stats = simulate_policy(grid, case['policy'])
        r, c = START_STATE
        expected = case['values'][r][c]
        result = {'R1': r1, 'R2': r2, **stats, 'expected_value': expected,
                  'return_difference': stats['average_return'] - expected}
        results.append(result)

        print(f'R1 = {r1}, R2 = {r2} | {EPISODES:,} episodes')
        print(f"Average return: {stats['average_return']:.4f} (VI value: {expected:.4f})")
        print(f"Average steps: {stats['average_steps']:.2f}")
        for outcome, percentage in stats['outcome_percentages'].items():
            print(f'{outcome}: {percentage:.2f}%')
        print()

    output = RESULTS_DIR / 'simulation_results.json'
    with output.open('w') as f:
        json.dump(results, f, indent=2)
    print('Simulation results saved to results/simulation_results.json')


if __name__ == '__main__':
    main()
