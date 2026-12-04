# CS50-Final-Project

Reinforcement Learning Playground: draw a maze in the browser and watch a
PyTorch agent learn to solve it.

## Layout

```
frontend/   Next.js + React + Tailwind. The grid editor, controls and charts. (A lot of files in here are fluff from initiating a React project)
backend/    Python + PyTorch. The grid world, the DQN agent, and a WebSocket
            server the frontend drives.
```

## Running it

You need to open two terminals.

```sh
cd backend
./venv/bin/uvicorn app:app --reload --reload-exclude 'test_*.py' --port 8000
```

```sh
cd frontend
npm run dev
```

Then open http://localhost:3000.

`backend/README.md` has more on the reinforcement learning itself, including
how to train from the command line with no browser involved.
