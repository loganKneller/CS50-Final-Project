# Design for Reinforcement Learning Playground

## Overview

The project is split into a browser interface frontend and a Python (mainly Pytorch) backend. The
frontend sends a maze that the user made and commands over a WebSocket. The backend creates an
environment and agent, trains or evaluates it, and sends back positions and
statistics for the interface to display.

- `frontend/app/page.tsx` holds the grid editor, training controls, and the
  logic that sends the current maze to the server.
- `frontend/app/useRlSocket.ts` manages the WebSocket, incoming messages, and
  downloading and uploading saved agents. `frontend/app/Chart.tsx` plots the
  statistics received during training.
- `backend/app.py` owns a `Session` for each WebSocket connection. It handles
  commands such as `configure`, `train`, `evaluate`, `export`, and `import`.
- `backend/gridworld.py` implements movement, walls, rewards, hunters, and
  shortest-path calculations. `GridWorld.step()` returns an observation,
  reward, and flags indicating whether an episode ended or timed out.
- `backend/agent.py` contains the PyTorch `QNetwork`, `ReplayBuffer`, and
  `DQNAgent`. The agent selects actions using an epsilon-greedy policy and
  learns from sampled transitions with a periodically updated target network.
- `backend/trainer.py` joins the environment and agent. `Trainer.train_step()`
  advances one step and collects statistics; `Trainer.evaluate()` runs a
  greedy episode without training. `backend/train.py` provides a command-line
  way to use the same components without the browser.
- `backend/test_server.py` exercises server behavior including stopping runs,
  changing speed, saving and loading agents, and using hunters.

## Key design decisions

### 1. One-hot encoding observations for a single maze

`GridWorld.observe()` uses a vector with one position for each grid cell. The
agent's cell is marked with a 1; when hunters are present, a second plane marks
their positions. This gives the network a straightforward input and lets it
learn an action for a position. It also lets an agent see the hunters it needs
to avoid.

An alternative would be to include the walls and goal in the observation, for
example as grid planes or a local view around the agent. The current encoding
is simpler for training on one fixed maze, but it does not describe the walls
to the network. A trained agent can therefore memorize a route instead of
learning how to navigate a different maze. The input also grows with the grid.
The **load onto this maze** feature makes that limitation visible.

### 2. Step-by-step training and a WebSocket

`Trainer.train_step()` performs one environment step at a time. The
command-line script can call it repeatedly, while `run_training()` in
`backend/app.py` can either run quickly in the background or send each move
to the browser in watch mode. A single WebSocket carries both commands and
updates for one session.

An alternative would be a single blocking training function with a separate
API for polling its results. The step-based approach shares the learning code
between the two interfaces and makes animation and stopping possible, but it
requires the server to manage an asynchronous task and yield to the event
loop. In fast mode `run_training()` periodically yields and throttles
statistics so it can still receive commands and avoid flooding the browser.

### 3. Reward shaping and episode limits

`GridWorld.step()` rewards reaching the goal and applies costs for movement and
bumps. `_shaping_bonus()` adds a potential-based term based on Manhattan
distance to the goal, giving the agent feedback before it happens to reach the
goal. Episodes also have a step limit so an early agent cannot wander forever.

The alternative is to rely on the goal reward and movement costs alone. That
is simpler, but exploration can take much longer when the agent rarely finds
the goal. Shaping introduces another parameter and may be less helpful in a
maze that requires a long detour away from the goal. `train.py --no-shaping`
allows the two approaches to be compared. `Trainer.train_step()` keeps a
timeout separate from a true terminal state when storing transitions.

### 4. Saving the maze with the agent

`Session.export_model()` in `backend/app.py` saves the network checkpoint with
the maze configuration. `Session.import_model()` can restore that pair or,
when asked, load the weights onto the current maze if the observation size is
compatible. The file is loaded with PyTorch's `weights_only=True` option.

Saving only the weights would make for a smaller conceptual format, but the
position-based observations mean that the weights are the most useful when viewed alongside the maze on which they were trained. Saving both makes it possible to restore
the original experiment from scratch. Simply loading saved checkpoint does not include the replay
buffer/optimizer state, so loading it is not an exact continuation of the
original training session.

## A challenge i overcame: stopping a training run

The server tests describe a race in which the session's `running` flag was set
inside a newly created training task. If a stop command arrived before that
task started, the task could set the flag back to true and continue running, and then
subsequent commands could then appear stuck while waiting for it to stop.

The fix was to set the flag in `Session.begin()` before creating the task and
to have `Session.stop()` clear it and wait for the task to finish. The fast
training loop also yields to the event loop periodically, and `Session.nap()`
checks for a stop during slow animated runs. `backend/test_server.py` contains
regression checks for rapid commands, stopping a fast run, changing speed, and
stopping at a slow speed.

## Looking back

One direction for further work would be an observation that describes the
walls and goal, combined with training across many mazes. That would let the
project better generalize,instead of just effectively memorizing a route for
one maze. Another improvement would be saving the optimizer and replay buffer
if exact training continuation were a goal.

Also, I think that if I could do this over again, I would have chosen a Python-native graphics interface instead of using React. Using a WebSocket to connect the two was a massive pain!

## AI disclosure

The two AI tools I used were:
- Claude Code, to help brainstorm ways of implementing certain features and to generate code for a handful of functions (which are commented to show that they were AI-generated)
- Codex, to provide higher-level design feedback after I implemented all of my code. 

Here are some representative examples:
- After finishing the frontend grid and the backend PyTorch environment, I asked Claude Code how it thought I should connect the two. It recommended using a WebSocket to connect them, and walked me through the implementation.
- In `agent.py`, originally implemented a more standard gradient descent algorithm (mean squared error). I asked Claude for its feedback, and it basically called me stupid and suggested I use Huber Loss, which I was unfamiliar with. After researching it and understanding what it did, I had Claude Code implement Huber Loss.
- I had Claude Code implement the drag-click feature of the frontend, which led to it essentially overhauling my frontend design (as the way I had originally implemented the UI made it very difficult to add drag-clicking). 

Because of the overhaul Claude Code made, I'd say that a large chunk of the frontend in `page.tsx` was AI generated; I will clarify, however, that the first implementation was written by me and was overhauled by Claude. Furthermore, a large chunck of `gridworld.py` was also written by Claude following my guidance of how to implement everything. 

Also, many of the multi-line comments that summarize functions were written after the fact by Claude Code.