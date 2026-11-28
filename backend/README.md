# Backend

The reinforcement learning half of the project. No web server yet - everything
here runs from the command line.

## Files

| file | what it does |
|---|---|
| `gridworld.py` | the maze: walls, movement, rewards. Pure Python, no PyTorch. |
| `agent.py` | the DQN agent: the neural network, replay memory, learning step. |
| `trainer.py` | runs the two together, one step at a time, and keeps stats. |
| `train.py` | command line script to train and watch the result. |
| `app.py` | the web server: wraps `Trainer` in a WebSocket for the browser. |
| `test_server.py` | regression tests - every one is a bug that actually happened. |

## Running it

```sh
./venv/bin/python train.py --size 16 --maze zigzag --steps 80000
```

Options: `--size`, `--maze {empty,simple,zigzag}`, `--steps`, `--seed`,
`--no-shaping`, `--every`.

## Results so far

| maze | shortest path | shaping | outcome |
|---|---|---|---|
| 16x16 simple | 30 | on | solves it in 30 steps, ~23k steps to learn |
| 16x16 simple | 30 | off | solves it in 30 steps, ~22k steps to learn |
| 16x16 zigzag | 52 | on | solves it in 52 steps, ~42k steps to learn |
| 16x16 zigzag | 52 | off | **never finds the goal** in 80k steps |

That last row is the argument for reward shaping: on a maze where the agent has
to walk away from the goal to get around a wall, random exploration alone never
stumbles into a reward, so there is nothing to learn from.

## Running the server

```sh
./venv/bin/uvicorn app:app --reload --reload-exclude 'test_*.py' --port 8000
```

The `--reload-exclude` matters: without it, saving the test file restarts the
server in the middle of the tests and they fail with a confusing
"service restart" error that looks like a real bug.

With the server running, in another terminal:

```sh
./venv/bin/python test_server.py
```

## Saved agents

"save agent" downloads a `.pt` file holding **both** the network weights and
the maze they were learned on. That pairing is not optional: the network's
input is a one-hot square number, so the weights only mean anything on the
exact maze that produced them - weights alone would be a puzzle piece with no
puzzle. Loading a file therefore redraws the board as well as restoring the
agent.

Files are read with `torch.load(..., weights_only=True)`. A `.pt` file is a
Python pickle, and loading an untrusted one without that flag can run arbitrary
code on the machine.
