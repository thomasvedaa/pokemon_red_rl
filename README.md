# pokemon_red_rl

Train and evaluate agents in Pokémon Red with PyBoy. See the [project overview](OVERVIEW.md) for the experiments, design decisions and lessons learned.

## Project structure

| Directory | Planned contents |
| --- | --- |
| configs/ | Game, training, and recording settings |
| src/environment/ | Emulator integration, observations, button inputs, and rewards |
| src/agent/ | Model and action selection |
| src/training/ | Training loop and evaluation |
| src/replay/ | Recording, playback, and video export |
| tests/ | Tests, including checks that replays reproduce the original episodes |
| roms/ | Local game ROM |
| states/ | Emulator save states for starting episodes |
| runs/ | One local directory per training run |

Git ignores all of `runs/` and tracks only placeholders in `roms/` and `states/`.

## Setup

Use Python 3.12 and place your original Game Boy ROM at `roms/Pokemon Red.gb`.
Run these commands from the project root on Linux:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Play and record

Running `python3 src/replay/session.py` without arguments defaults to play.
When launched with system Python, the script uses the local `.venv` if available.

```sh
.venv/bin/python -m src.replay.session play
```

Hold Tab for 25× speed during play or replay. Release it to return to normal speed.
Recordings always start playback at normal speed.
Tab is a manual viewer control, excluded from recorded inputs and agent actions.

Use the arrow keys to move, X for A, Z for B, Enter for Start and
Backspace for Select. Press Escape or close the window to finish recording.
Use the game's Save menu to save progress. PyBoy writes cartridge RAM
next to the ROM on normal exit. Playback leaves that file alone.

## Watch or verify

Run `python3 replay.py` to browse recordings in a desktop window (requires Tkinter).
Double-click a recording or press Enter to play it. Press Esc to return to the list.


```sh
.venv/bin/python -m src.replay.session replay
.venv/bin/python -m src.replay.session verify
```

Both commands use the latest completed recording. Append a directory such
as `runs/manual/20261220-140000-000000` to select an older session. Escape stops
playback early. Verify runs without a window at maximum speed and reports FPS.

Each recording contains an initial emulator state and a JSON file with
frame-indexed button changes, frame count, ROM checksum, PyBoy version
and a digest of all rendered frames. Playback checks the digest at the end.
Only load trusted recordings. PyBoy warnings about optional Pillow and
FFmpeg plugins do not affect input recording. No video file is produced.

Run the local ROM integration test with
`.venv/bin/python -m unittest discover -s tests`.

## Charmander starting point

During manual play, finish the dialogue after choosing Charmander. Once
you can move freely, release all game buttons and press F5. Check the
terminal for "Saved base". The game does not check your party automatically.

Run `python3 src/replay/session.py base` from the project root to start a
new recording from `states/charmander.state`. These sessions leave the
regular cartridge save untouched. F5 never overwrites an existing base.
Move the file aside first if you want to replace it.

## Headless generations

Run `python3 train.py` for three generations of 12 agents, 1,000 steps
each. Change the budget with e.g. `python3 train.py --generations 5 --steps 2000
--agents 12 --workers 8`. No game window opens during evaluation.

Open `python3 replay.py`, select an evolution run and double-click a winner.
Clear **Best per generation** to see the entire ranking. Refresh after a
generation finishes. Manual and random recordings have their own menu entry.

Each agent scores one episode from the same starting state using the same
random seed. The linear policy pools four frames and samples from seven
action scores. The highest-scoring policy survives unchanged, while the
others are mutations of the top quarter. This is an evolutionary baseline,
not PPO. The ranking measures performance on one scenario, not generalization.

Standard evolution uses `runs/evolution/run1/`, `runs/evolution/run2/` and so on.
The `--fast` option uses independent numbering under `runs/fast_evolution/`.
Each launch creates one run containing all generations. The first agent of
the first standard run is in `runs/evolution/run1/gen-0001/agent-001/`.
Manual recordings, random episodes and benchmarks use separate folders
under runs/ and do not consume training numbers.

Each training directory contains config.json and numbered generation
folders. Each completed generation has ranking.json, sorted by decreasing
reward with ties broken by agent number. Each agent folder holds model.npy,
initial.state, session.json and report.html. To seed a fresh population
from a saved policy, use `python3 train.py --model PATH/TO/model.npy`.
Use a new `--seed` to try a different action sampling sequence.

### Fast evolution

```bash
python train.py --fast --agents 100 --workers 12 --generations 5 --steps 1000
```

Twelve workers evaluate 100 policies per generation. Each worker keeps the
button sequence in memory while PyBoy skips intermediate rendering. The
winner's inputs are replayed once with full rendering and the score is
checked before publishing the ranking. Only the winner has a saved model,
report and replay. All 100 scores remain in `ranking.json`.

Fast evolution uses the version 7 PPO reward rules, including the wild
damage cap. The policy still uses only the four pooled frames. Scores
from standard evolution use older rewards and are on a different scale.

## Random baseline

Run `python3 random_agent.py` to record 1,000 random actions without a
window. Set `--steps` or `--seed` as needed. This agent does not learn.

## Episode statistics

After an agent run, select the recording in replay.py and click
**Report** to open its local HTML report. Each new run also stores the raw
metrics in session.json under stats. Older runs have no report.

Heatmaps count the initial position and exploration samples outside battles and detected text boxes. Steps per second includes recording and display time.
Use the same rendering mode when comparing throughput.

Only screen frames enter the observation. The English Red RAM reader supplies
diagnostics and reward inputs. Each episode starts with current progress
already credited. New outdoor tiles earn 0.1 for the first 30 discoveries
per map, then 0.05 through 60, 0.02 through 100 and 0.005 thereafter.
Indoor tiles cap at 0.01. Indoor maps earn 1, ordinary outdoor maps 10,
Route 1 earns 15, Viridian Forest 40 and new towns after Pallet 50.
Route 1 adds 10 once for each third and 15 for reaching rows 0–2.
Reports track the furthest milestone up to Pewter City and the northernmost
sampled Route 1 row, regardless of the final position.

Collecting the parcel earns 30, delivery 50 and the Pokedex 30. Other
story events earn 10, trainers 5, species 10 and badges 150. Battle rewards apply to new runs. The lab rival
awards 0 on entry, then 30 for winning or -5 for losing. Each new highest
level earns 2 through level 8, 1 through 12, 0.5 through 16 and 0.1 afterward.

Only new geography resets the exploration counter. The first two wild
encounters per Route 1 section pause the counter once per episode.
Subsequent wild battles and the Start menu consume this budget. Trainer
battles and detected dialogue pause it. The penalty per step is 0.01 after
50, 0.02 after 100 and 0.03 after 200. At 300 the episode is truncated.
Blocked movement or waiting after 20 stationary steps costs 0.01 per step.
Repeated cycles cost 0.02 and the Start menu costs 0.01 per visible step.
Old scores remain unchanged and use their original reward scales.
See src/environment/constants.py for supported event flags and weights.

## Benchmark parallel environments (Linux)

Run `.venv/bin/python benchmark.py` from the project root. To change the
sweep, use e.g. `--counts 4 8 12 --seconds 5 --repeats 3`. Results go to
`runs/benchmarks/benchmark-*.csv`. Compare median_steps_s for aggregate throughput
and batch_ms for the time to advance all environments by one action.

One environment runs in-process. Larger counts use Gymnasium AsyncVectorEnv
with one forked process per emulator and shared observation buffers.
Each configuration starts at the Charmander state and warms up for 32
actions. Timed trials continue the same episode with seeded random inputs.
One step covers 24 emulator frames. Timings include observations, reward
calculation and vector communication, excluding startup, recording and PPO.

## PPO with a convolutional policy

Install the optional CPU dependencies on Linux in the project environment:

```sh
.venv/bin/python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-ppo.txt
python3 train_ppo.py --updates 10 --envs 8 --rollout 256 --steps 1000
```

All training environments share one Stable-Baselines3 PPO CnnPolicy.
Each update collects envs × rollout training steps, then optimizes the
network for four epochs. The example collects 20,480 training steps.
The episode length limit applies to training and evaluation. Training
continues across rollout boundaries. Only evaluations are recorded.

Every tenth update and at the final update, new PPO runs evaluate five
action sampling seeds (training seed + 1 through + 5) from the same
Charmander state. The viewer ranks checkpoints by mean reward. Replay
shows the highest-scoring episode and Report lists all five outcomes.
The checkpoint's evaluation.json and the run's scores.csv include reward
statistics, rival win rate, Route 1 and Viridian City rates and furthest
milestone. Historical single-seed runs retain their original behavior.

Compare runs using the same reward rules,
episode limit and starting state. Compare training budgets by total steps,
not by counting generations and updates.

PPO uses its own numbering under runs/ppo/run1, runs/ppo/run2 and so on.
Each run has config.json, scores.csv and best.txt (the best update folder).
Each update folder holds model.zip, initial.state, session.json and report.html.
Load a trusted checkpoint with Stable-Baselines3 PPO.load. Evolution's
model.npy files use a different architecture and cannot initialize PPO.

### Resume PPO training

Run `python3 train_ppo.py --resume runs/ppo/run3 --updates 300` to continue
from the last saved update in that run. The target is the total update
number. Omit --updates to use the original target. Saved settings override
environment, rollout, episode length and seed flags. The model and optimizer
are restored, while emulators restart from the base state. Only resume
trusted checkpoints. Stop any other trainer writing to that run first.

### Fresh PPO runs

Each new PPO run starts with randomly initialized weights and a new
optimizer. The same seed reproduces the same initialization. Only --resume
loads a previous checkpoint, continuing in that same directory.
Use --prepare to record the untrained model and stop before learning.

### Recurrent PPO with exploration memory

Run `python3 train_ppo.py --memory --updates 300 --envs 12 --rollout 512 --steps 4000`
to train from fresh weights. Omit --memory for the original screen-only CNN.
Resume uses the saved architecture automatically. Choose PPO LSTM in replay.py.

MultiInputLstmPolicy combines CNN features from the original four frames
with a flattened 15 × 15 local visit grid and 16 rows of action history.
The grid uses map coordinates internally. Each cell holds log2(1 + samples)
divided by four, capped at one. Zero means no recorded visit, which may
also mean an impassable tile. The grid does not expose terrain or goals.
History runs oldest to newest, with seven one-hot action flags and a final
position-change flag. Empty rows contain zeros. The LSTM uses 128 hidden
units. Episode resets clear all three memories. Resume restores weights
and optimizer state and starts fresh episodes. Reward rules are unchanged.

### Navigation context and parcel objectives

New agents have seven actions (wait, directions, A and B). Manual play
retains Start. Pre-v2 PPO checkpoints automatically keep the old action
space, observations and scoring when resumed.

With --memory, the context vector contains two counters (steps since moving
and since discovering a tile, clipped at 300 and scaled to 0–1), four flags
for the last movement direction on the current map and three mode flags
(exploration, detected text box, battle). The screen preprocessing is unchanged.
Viridian City pays 50, the first Viridian Mart visit pays 20, pickup pays
30, returning to Pallet with the parcel pays 30 and delivery pays 50.
These bonuses are separate from tile rewards and other story events.

### Battle progress (environment version 3)

New PPO runs use learning rate 0.0001 and entropy coefficient 0.03.
Resuming older runs keeps their prior settings and scoring. Wild and trainer
battles award 0.1 per observed drop below the opponent's lowest HP so far.
Damage and PP expenditure reset the battle timer. After 30 steps without
progress the cost is 0.02 per step. At 200 the episode is truncated.
This budget runs independently of the geographic exploration timer.

### Global and dialogue limits (environment version 4)

New runs charge 0.01 per detected dialogue step after 20 consecutive steps,
rising to 0.05 after 50. A previously unseen lower-box text sample or
game progress resets the dialogue inactivity clock. At 150 consecutive
dialogue steps without progress, the episode ends. Text detection is a
tile-based heuristic, so partial lines can count as new samples.

A separate 500-step timer runs in every mode. New territory, tracked story
events, trainer and rival wins, discoveries of owned species, badges, parcel
return and enemy HP reductions count as progress. Opening a menu, spending
PP or cycling through dialogue does not reset this timer. Battle inactivity
now costs 0.01 per step after the existing grace period. Reports show which
stall limit was reached. Resumed checkpoints keep their original rules.

### Battle and movement rewards (environment version 5)

New runs score 0.3 per point of damage below the opponent's previous HP
minimum and 1 for observing a wild opponent drop to zero HP. The first
Growl is free. Another Growl without intervening damage costs 0.2 and does
not reset the battle timer. The rival win remains worth 30.
Move detection compares move IDs and PP at consecutive action boundaries.

The latest 50 movement samples include the destination and exclude waits,
menus and battles. Visits are keyed by map and coordinates. The third
visit costs 0.02, the fourth 0.05 and subsequent visits 0.10. This replaces
the exact cycle penalty. Tiles that leave the window do not earn discovery
points again. Resumed runs keep their previous scoring rules.

### Simplified PPO rewards (environment version 6, run12 onward)

New PPO runs award 0.05 per unique tile, 5 per new map, 1 per highest
level gained, 0.1 per enemy HP removed, 10 for defeating the lab rival,
20 extra for Viridian City, 20 for collecting the parcel, 30 for delivery
and 50 per badge. Each step costs 0.001 and losing the lab battle costs 1.
The episode ends after 750 steps without progress in any mode, the episode
limit or all eight badges. Positive events and new tracked story or trainer
flags reset the progress timer. The earlier shaping rules remain available
for older runs. The five trials vary policy sampling, not the game start.

### Wild battle reward cap (environment version 7, run14 onward)

Start a fresh run with 16 environments and up to 10,000 steps per episode.

```bash
python train_ppo.py --memory --updates 600 --envs 16 --rollout 256 --steps 10000
```

Each map pays for the first 50 HP of wild damage per episode, worth at most
5 points. Leaving and returning preserves the remaining budget. Wild damage
never resets the 750-step progress timer. Trainer damage remains uncapped
and level gains still count as progress. Resuming a version 6 checkpoint
keeps its original reward rules and CSV columns.

Each checkpoint records parcel pickup and delivery separately for all five
seeds in `evaluation.json`. The terminal, HTML report and `scores.csv` show
the fraction of episodes that reached each milestone.
