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
`--no-shaping`, `--hunters N`, `--chase 0.8`, `--every`.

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

### With hunters

Hunters chase the agent along breadth-first distances, so a wall between them
makes them go around rather than press against it. They move 80% of the time
toward the agent and 20% at random. All runs below are a 10x10 `simple` maze
whose shortest path is 18 steps:

| hunters | steps | reaches the goal | caught | greedy run |
|---|---|---|---|---|
| 0 | 30k | 100% | - | 18 steps |
| 1 | 60k | 80% | 20% | 20 steps |
| 1 | 150k | 92% | 8% | 18 steps |
| 2 | 150k | 67% | 33% | 20 steps |

Two things worth noticing. Hunters cost roughly five times the training, which
is why the UI scales its suggested step count by the number of them. And with
one hunter the agent eventually recovers the optimal 18-step path - it isn't
avoiding the hunter by going around, it has learned to time its run so the
hunter can't intercept.

The observation grows a second plane when hunters are present, marking where
they are. Without that the agent is being asked to dodge something it cannot
see. A maze with no hunters keeps the original single-plane observation, so
agents saved before hunters existed still load.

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
