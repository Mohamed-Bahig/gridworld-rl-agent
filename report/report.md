# Assignment 4 - Reinforcement Learning

## GridWorld: Value Iteration and Policy Iteration

Artificial Intelligence | Alexandria University, Faculty of Engineering, CCE

## 1. Introduction

The goal is to find the optimal policy for an agent in a 5 x 5 GridWorld. The agent selects actions to maximize its expected discounted total reward. We solve the problem using Value Iteration, then use Policy Iteration as the bonus and run simulations to check the policies.

## 2. Problem setup

We use coordinates (row, column), with row 0 at the top. Each cell has a reward collected when its action is taken. The top-left and top-right cells are terminal states R1 and R2. Their only action is Exit, so their values are fixed to their rewards. At all other states, actions are Up, Down, Left and Right.

| 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| R1 | +1 | 0 | -1 | R2 |
| +2 | +1 | 0 | -1 | -2 |
| +2 | +1 | 0 | -1 | -2 |
| +2 | +1 | 0 | -1 | -2 |
| +2 | +1 | 0 | -1 | -2 |

The intended direction has probability 0.7 and each of the three other directions has probability 0.1. A move outside the grid leaves the agent in its current cell. We use a discount factor of 0.95.

## 3. Value Iteration

V(s) = R(s) + gamma * max_a sum(P(s' | s, a) V(s'))

We initialize nonterminal values to zero and keep terminal values fixed. Each sweep updates all nonterminal cells from the previous value grid using the Bellman equation. We stop when the maximum change is below 10^-6. The greedy action is the one giving the largest expected value.

| (R1, R2) | VI iterations | V(4, 2) |
| --- | --- | --- |
| (100, 110) | 54 | 70.9878 |
| (10, 100) | 59 | 58.9489 |
| (1, 10) | 281 | 32.1769 |
| (10, 15) | 278 | 32.2111 |

## 4. Results and policy explanations

### Case 1 - R1 = 100, R2 = 110

![Case 1 policy and values](../results/figures/case_100_110.png)

Both terminal rewards are attractive. The policy goes left and up on the left side, and mostly up or right on the right side. Although R2 is slightly larger, taking a shorter route to R1 can save discounting and collect positive left-column rewards.

For the chosen starting cell (4, 2), the optimal action is Left. Its value is 70.99. In simulation, most episodes exit at R1 (86.05%), while 13.95% exit at R2. Both are worth pursuing compared with collecting small rewards forever.

### Case 2 - R1 = 10, R2 = 100

![Case 2 policy and values](../results/figures/case_10_100.png)

R2 is much more valuable than R1. In the top row, the policy heads right toward R2. The lower rows generally move up, while the cells near the left terminal move right to avoid leaving with the small reward R1. The agent accepts the negative rewards on the right when necessary to reach 100.

The starting cell has value 58.95. The policy reaches R2 in 98.40% of runs; slips cause the remaining 1.60% to exit at R1. Discounting and movement uncertainty still matter, but the reward difference makes R2 the preferred goal.

### Case 3 - R1 = 1, R2 = 10

![Case 3 policy and values](../results/figures/case_1_10.png)

Both terminal rewards are small compared with the value of collecting repeated positive rewards. If the agent could collect +2 forever, its discounted return would be 2 / (1 - 0.95) = 40. Random movement reduces the achievable value, but the bottom-left cell is still worth 36.83.

The policy moves left toward the positive-reward column and down near R1 to avoid exiting. From (4, 2), the value is 32.18. In the simulation, 88.79% of episodes reached the 500-step limit. Some episodes exit because a random slip can still take the agent into a terminal.

### Case 4 - R1 = 10, R2 = 15

![Case 4 policy and values](../results/figures/case_10_15.png)

The terminal rewards increased to 10 and 15, but are still smaller than the value of staying in the positive-reward region. The bottom-left cell is worth 36.87 and the starting cell is worth 32.21. The greedy policy remains the same as in Case 3.

The simulator uses the same seed for every case. Because the actions are identical to Case 3, the trajectories, average length and outcome percentages are identical. The mean return increases slightly because an exit, when it occurs, now collects a larger reward.

## 5. Simulation

For each case, we simulated 10,000 episodes from the bottom-middle cell (4, 2), using random seed 42 and the Value Iteration policy. After each action, we collect the current reward with discount 0.95^t and sample the next state from the transition model. The Exit action counts as a step. Each episode stops after Exit or after 500 actions.

| (R1, R2) | V(4, 2) | Mean return | Mean steps | R1 % | R2 % | Limit % |
| --- | --- | --- | --- | --- | --- | --- |
| (100, 110) | 70.9878 | 70.9708 | 10.76 | 86.05 | 13.95 | 0.00 |
| (10, 100) | 58.9489 | 58.8747 | 10.91 | 1.60 | 98.40 | 0.00 |
| (1, 10) | 32.1769 | 32.1623 | 471.90 | 11.02 | 0.19 | 88.79 |
| (10, 15) | 32.2111 | 32.1924 | 471.90 | 11.02 | 0.19 | 88.79 |

The simulated mean returns are within one estimated standard error of the Value Iteration values in all four cases. Large terminal rewards lead to short episodes. Small terminal rewards lead to much longer episodes in the positive-reward area. A timeout means that the agent had not exited by the step limit; it can still exit later because of random movement.

## 6. Testing and conclusion

All 16 automated tests passed. We checked reward timing, transition probabilities, wall collisions, terminal values, convergence, policy agreement, all eight random seeds, simulated outcomes and the four annotated figures.

The reward design changes the optimal behavior. Value Iteration and Policy Iteration agree in every case. The simulator provides experimental support for the policies computed by the two algorithms.

## 7. Bonus - Policy Iteration

Policy Iteration starts with a random policy (seed 42). First, policy evaluation computes the current policy values by repeated sweeps until the maximum change is below 10^-6. Then policy improvement selects the best action in every state. We repeat these steps until the policy is unchanged.

Random initial policy (X = Exit):

```text
X U U L X
D D D U U
R U U U D
D U D R D
R L U D R
```

| (R1, R2) | PI rounds | VI sweeps | PI ms | VI ms | Same policy |
| --- | --- | --- | --- | --- | --- |
| (100, 110) | 4 | 54 | 5.7 | 4.5 | Yes |
| (10, 100) | 5 | 59 | 14.0 | 5.0 | Yes |
| (1, 10) | 4 | 281 | 17.9 | 23.0 | Yes |
| (10, 15) | 5 | 278 | 23.9 | 23.1 | Yes |

Both methods produced the same policies in all four cases. The values differed by less than 0.0001. The times shown are from one run by Student 2 and naturally vary with the computer. Policy Iteration needs fewer improvement rounds, but each round includes multiple evaluation sweeps.

We also ran Policy Iteration with seeds 1 to 8 in each case. Every run converged to the same final policy in 3 to 5 rounds.
