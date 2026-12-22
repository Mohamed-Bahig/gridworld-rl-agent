from gridworld.value_iteration import main as run_value_iteration
from gridworld.policy_iteration import main as run_policy_iteration
from gridworld.simulator import main as run_simulation
from gridworld.visualization import main as run_visualization


def main():
    run_value_iteration()
    run_policy_iteration()
    run_simulation()
    run_visualization()


if __name__ == '__main__':
    main()
