# Pokémon Red RL — project history and design decisions

The long-term goal is to learn enough of Pokémon Red to finish the game. Our current test is much smaller. Can an agent leave Oak’s lab, travel north through Route 1, collect Oak’s Parcel in Viridian City and bring it back?

**The main lesson so far is that a higher score can hide worse navigation.** One of our highest-scoring agents explored houses, won the rival battle and barely entered Route 1. That observation changed both the reward system and how we judge a run.

This document explains the experiments and their rationale. See the [README](README.md) for installation, commands and controls.

## Why we started with replays

We chose the original Game Boy version of Red because PyBoy can run many independent copies on one machine. Before training anything, we needed to answer a basic debugging question. If an agent gets an unexpectedly high score, can we watch exactly what it did?

We first played manually and recorded the emulator state, the frames on which buttons changed and a digest of all displayed frames. Playback restores the state and repeats those inputs. It checks the ROM and PyBoy version first, then compares the frame digest after playback. This lets us inspect a trajectory without running the policy again. Matching frames verify the visible sequence, but do not prove that every internal memory value matched.

We added a shared starting state after choosing Charmander. This skips the introduction and gives each episode a comparable starting point. The manual save shortcut protects the existing base from accidental replacement. Fast-forward belongs to the viewer and is unavailable to the agent.

Relevant files: [session.py](src/replay/session.py), [episode.py](src/replay/episode.py), [replay.py](replay.py).

## What the agent experiences

The [Gymnasium environment](src/environment/environment.py) separates the game, the evidence available to the policy and the rules used to score behavior.

1. Reset restores the Charmander state and clears episode history.
2. The policy chooses a direction, A, B or wait. A normal step holds a button for eight frames and releases it for sixteen. Waiting advances the same amount of game time.
3. The environment converts the screen to grayscale, averages neighboring pixels and stacks the last four observations. This preserves short-term motion at a lower computational cost.
4. The [memory reader](src/environment/memory.py) samples the map, position, party, battle state, Pokédex, badges and selected event flags. The [reward logic](src/environment/rewards.py) compares them with episode history.
5. Training continues until the episode reaches the badge goal, runs out of steps or stalls. The badge goal is currently all eight badges. Beating the Elite Four remains a separate, unimplemented success condition.

Early policies received only screen observations. The memory experiment also uses a local visit grid and action outcomes derived from positions. The policy still receives no absolute coordinates, map ID, HP, reward flags or target route.

## How the learning method evolved

| Experiment | What we wanted to learn | What we found |
| --- | --- | --- |
| [Random agent](random_agent.py) | Can the environment, scoring and replay pipeline work together? | Random play produced valid recordings and exposed which rewards an agent could earn by chance. We have no large statistical random baseline yet. |
| [Evolution](train.py) | Can a tiny visual policy improve through selection alone? | We pooled frames into coarse regions, ranked policies by episode reward, retained the winner and mutated successful parents. Scores improved in short trials. A shared sampling seed made comparisons repeatable but allowed specialization to one sequence. |
| [PPO with a CNN](train_ppo.py) | Can a model learn which actions contributed to later rewards? | Parallel emulators collect experience for one shared policy. The CNN learns visual features, the actor chooses actions and the critic estimates future return. The agent learned parts of the opening, while navigation remained inconsistent. |
| Recurrent PPO | Does remembering recent decisions and explored tiles help the agent leave familiar areas? | Training, checkpoint loading and replay work in short tests. The performance comparison is still open. |

An evolutionary generation compares several policies. A PPO update trains one policy on a batch of experience. An episode can span multiple updates. A saved PPO replay is a separate evaluation from the Charmander state, so it shows one example of the checkpoint’s behavior.

## How the agent changed our reward design

### Walking in circles and opening menus

First visits earned points, while revisiting tiles cost nothing. The agent could explore a room early and then spend the rest of the episode going in circles. Our first detector recognized only alternating pairs of tiles. We expanded it to repeated paths of several lengths and ignored pauses between moves.

We also suspected that opening the Start menu generated exploration points. Replaying a saved winner showed no direct reward from the menu. It did, however, clear the stationary counter. We now pause movement history while the detected Start menu is open, charge a small cost and exclude menu frames from exploration. The detector uses the English ROM’s screen layout and may miss other menus.

### Winning versus completing the rival battle

The lab script heals the party and records battle completion after either outcome. We checked a recorded win and loss. The starter gained experience only in the winning replay. We now track entry separately and check experience gain when the completion flag appears. A loss cancels the entry bonus. A win can also earn level progress. This inference is specific to the opening battle with the saved starter.

### Grinding in grass, then avoiding grass

A level once paid as much as reaching a new map. Level gains also reset the inactivity counter. Staying in grass could therefore be profitable. We reduced level rewards as the party grew stronger and made geographical progress responsible for resetting the exploration budget.

Counting every wild battle against that budget introduced the opposite incentive. The agent could score well by visiting houses and avoiding the trip north. We now give the first two wild encounters in each Route 1 section a pause in the exploration timer. Returning to the same section does not renew that allowance. Later encounters consume the budget, so an episode can still end during battle.

### Rewarding travel

We reduced indoor rewards, introduced diminishing returns for discovering more tiles on the same map and added one-time milestones for Route 1, its northern exit, towns and parcel objectives. The report now separates the furthest geographical milestone from total reward. It keeps the northernmost Route 1 position even if the agent returns to Pallet Town.

These choices encode our knowledge of the early route. They may need revision when the agent must backtrack deliberately, especially when returning the parcel. See [constants.py](src/environment/constants.py) and [rewards.py](src/environment/rewards.py) for the exact rules.

## PPO experiment log

The observations below describe saved evaluation episodes. They do not cover every training environment. Reward definitions, episode limits and initial weights changed between experiments.

| Run | Question and outcome |
| --- | --- |
| run1 | A short integration test established that the CNN could train, save, reload and produce verifiable replays. |
| run2 | The agent collected exploration points inside Oak’s lab. None of the saved evaluations left it. A narrow loop detector missed most repetitive movement. |
| run3 | Stronger incentives for the rival battle and progression coincided with leaving the lab and reaching Route 1. A high-scoring evaluation spent time leveling in grass. We also tested continuing interrupted training from a checkpoint. |
| run4 | We transferred weights from run3 update 80, lowered level rewards and extended episodes. The score leader barely entered Route 1. Another checkpoint traveled farther with fewer points. This was a transfer experiment, so it is a poor control for a fresh start. |
| run5 | We started from fresh weights with the revised travel incentives. Update 30 reached the middle of Route 1. Later saved evaluations through update 160 did not surpass that point. All evaluations in that snapshot hit the stagnation limit. |
| run6 | Fresh RecurrentPPO experiment using the same reward rules as run5. The question is whether additional memory improves navigation. Update 100 reached Viridian City but frequently selected Start. This motivated removing Start for new agents and adding navigation context and parcel milestones. |

## What memory adds in run6

- **Local exploration grid.** A player-centered window shows how often nearby tiles on the current map were sampled. An empty cell might be unexplored or impassable. The grid provides no collision labels.
- **Action history.** The last sixteen choices include a flag for whether the player changed position. This can help distinguish a blocked direction from a successful move.
- **LSTM.** The recurrent network carries information between decisions, including during evaluation. It could help the policy reconnect what happened before and after an encounter. Whether it learns to do that is an experimental question.

All three reset with the episode. The learned weights persist across updates. A new PPO run starts with fresh weights. Resuming restores weights and optimizer state, while the emulators begin fresh episodes. Reusing a seed can reproduce initial weights without transferring any learning.

## Training and inspection workflow

The [parallel benchmark](benchmark.py) measured environment throughput without recording or neural-network training. Throughput improved substantially up to about twelve emulators on the tested laptop, then gains slowed. This informed the worker count. It does not establish the fastest configuration for LSTM training.

Training runs headlessly. We reduced checkpoint and evaluation frequency to every tenth PPO update and the final update to limit recording time and disk use. Progress bars show training progress. Checkpoints protect work when a terminal is interrupted. Open the viewer in a separate terminal so launching it does not stop training.

Evolution stores ranked agents under `runs/evolution/runN/`. Fast evolution saves generation winners and rankings under `runs/fast_evolution/runN/`. PPO stores checkpoints under `runs/ppo/runN/`. Manual sessions, random recordings and benchmarks have separate directories. ROMs, save states, models and local results are excluded from Git.

When reviewing a checkpoint, start with the [episode report](src/replay/report.py). Compare the furthest milestone, action distribution, encounters and reward breakdown. Then watch the replay. Heatmaps show sampled occupancy, so a dark tile can mean time spent stuck rather than many separate visits. The viewer’s “Best” label follows evaluation reward.

## What we have verified

- [Environment tests](tests/test_environment.py) cover the Gymnasium contract, frame shapes, action handling, reset, episode limits and memory observations.
- [Reward tests](tests/test_rewards.py) cover one-time credit, rival outcomes, repeated movement, menu behavior, stagnation, route milestones, diminishing returns and the wild encounter allowance.
- [Replay tests](tests/test_replay.py) exercise recorded inputs, protected base saves and frame-by-frame reproduction using a temporary ROM copy.
- [PPO tests](tests/test_ppo.py) exercise short training runs, checkpoint scheduling, continuation, model loading and replay verification for both policy types.

The full suite uses the local ROM, base state and PPO dependencies. Tests can be skipped without them. Passing these checks verifies the implementation. It does not establish that a policy has learned a reliable route.

## What would count as improvement?

Compare run5 and run6 at equal training budgets using multiple evaluation seeds. Track how often the agent wins the rival battle, crosses Route 1, reaches Viridian City and returns with the parcel. Also record where episodes stall and whether they end mid-battle.

The three memory features were introduced together. Separate experiments would be needed to attribute improvement to any one of them. Curriculum training from later save states, explicit navigation goals, terrain maps and direct party or battle statistics as policy inputs have been discussed and remain future experiments.
