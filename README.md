# Reinforcement Learning Playground

By Logan Kneller

Video link: https://youtu.be/5pe8MkSHWU8

Reinforcement Learning Playground lets you draw a maze in yourgibrowser and
watch an agent learn to navigate it. You can add walls and "hunters", train an
agent, and see how often it reaches the goal. It's meant for anyone curious
about reinforcement learning who wants to experiment with a small environment
and see what happens as the problem changes, or for anyone that just wants to see an agent "evolve" in real time

The frontend is built with Next.js and React. The Python backend runs the grid
world and a PyTorch deep Q-network (aka DQN), and sends training updates to the
browser over a WebSocket. Note that use of a WebSocket leads to the user having to start the frontend and backend seperately.

## Requirements

- Python 3.9, and pip
- Node.js 20.9 or newer and npm
- A web browser and an internet connection to install dependencies

No API keys or database are required! The setup below assumes a macOS or Linux
terminal and that you have opened a terminal in the project folder, the folder
containing `backend` and `frontend`.

## Setup

Install the backend dependencies in a virtual environment:

```sh
cd backend
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
cd ..
```

Then install the frontend dependencies:

```sh
cd frontend
npm ci
cd ..
```

PyTorch is a relatively large dependency, so the backend installation might take a while if it isn't installed already. 

## Running the app

Start the backend from the backend project folder:

```sh
cd backend
./venv/bin/uvicorn app:app --port 8000
```

Leave that terminal running. Then, Open a second terminal in the project folder and
start the frontend:

```sh
cd frontend
npm run dev
```

Then open <http://localhost:3000>. You should see the playground grid and controls,
with the Python server shown as connected rather than "not connected". Both
servers need to stay running while you use the app. Press Ctrl+C in each
terminal when you're done to stop them.

By default, the frontend connects to `ws://localhost:8000/ws`. No configuration
is needed for the local setup above. To use a different WebSocket address, set
`NEXT_PUBLIC_RL_SERVER` before starting the frontend; the address must be
reachable from your browser.

## Using the playground

1. Choose any of the following tools above the grid: **wall**, **start**, **goal**, **hunter**, or
   **erase**. Then, click or drag on the grid to edit it. Use the grid-size slider to
   change its dimensions, or **clear grid** to start over. Leave a route from
   start to goal.
2. Set the number of background steps and click **train**. Training runs in the
   background while the charts show goal success and episode length. With
   hunters, a chart also shows how often the agent is caught.
3. Click **run trained agent** to watch a run using what the agent has learned.
   Use the speed slider to adjust the animation. Alternatively, click **watch
   it learn** to see training moves as they happen, and **stop** to end a run.
4. Use **forget training** to start a fresh agent. Editing the maze also causes
   a new agent to be created the next time you train or run it.
5. Use **save agent** to download the agent and its maze as a `.pt` file.
   **Load agent** restores both; **load onto this maze** keeps the current maze
   and loads the saved weights when the observation shapes are compatible.
   An agent trained on another maze may get stuck: it has learned positions on
   its original grid, not a general understanding of walls.

Training is stochastic, and a larger maze or hunters can require substantially
more steps. If the agent has not learned a route yet, try training longer or
start with a smaller, simpler maze.

## Command-line training and tests

With the backend dependencies installed, you can train without the browser:

```sh
cd backend
./venv/bin/python train.py --size 16 --maze zigzag --steps 80000
```

For the server regression tests, start the backend as described above, then run
this in another terminal from the project folder:

```sh
cd backend
./venv/bin/python test_server.py
```

See `backend/README.md` for more on the agent, available command-line options,
and experiments.
