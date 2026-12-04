"""The web server: wraps Trainer in a WebSocket so the browser can drive it.

Run it with:

    ./venv/bin/uvicorn app:app --reload --port 8000

    (while in CS50-Final-Project/backend, of course)
Everything happens over a single WebSocket connection at /ws. The browser sends
short commands ("configure", "train", "stop") and the server streams back
frames and statistics. Keeping it to one connection means there's no session id
to pass around and no second code path to debug.
"""

import asyncio
import base64
import io
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from agent import DQNAgent
from gridworld import GridWorld
from trainer import Trainer

app = FastAPI(title="Reinforcement Learning Playground")

# The browser is served from a different port than this server, so without
# this the browser blocks every request before it's even sent.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_GRID = 32              # refuse silly grid sizes
MAX_STEPS = 1_000_000      # refuse silly training runs
YIELD_EVERY = 256          # see the comment in run_training()
SLEEP_SLICE = 0.05         # longest nap we take without checking for a stop
MAX_MODEL_BYTES = 8 << 20  # refuse absurd uploads
SAVE_FORMAT = "rl-playground-session-v1"
Sender = Callable[[Dict[str, Any]], Awaitable[None]]


class Session:
    """One grid, one agent, one training loop."""

    def __init__(self) -> None:
        self.trainer: Optional[Trainer] = None
        self.running = False
        self.task: Optional[asyncio.Task] = None

        # None means "run flat out". A number means watch mode at that many
        # steps per second. The running loop re-reads this every step, so the
        # speed slider can change it mid-run without restarting anything.
        self.steps_per_sec: Optional[float] = None

    def configure(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Build a fresh environment and an untrained agent from the UI's grid."""
        width = int(msg.get("width", 16))
        height = int(msg.get("height", 16))
        if not (2 <= width <= MAX_GRID and 2 <= height <= MAX_GRID):
            raise ValueError("grid must be between 2x2 and {}x{}".format(MAX_GRID, MAX_GRID))

        walls: List[Any] = msg.get("walls") or []
        hunters: List[Any] = msg.get("hunters") or []
        env = GridWorld(
            width=width,
            height=height,
            start=tuple(msg["start"]),
            goal=tuple(msg["goal"]),
            walls=[tuple(c) for c in walls],
            hunters=[tuple(c) for c in hunters],
            hunter_chase=float(msg.get("hunterChase", 0.8)),
            shaping=bool(msg.get("shaping", True)),
        )
        agent = DQNAgent(
            n_obs=env.n_obs,
            eps_decay_steps=int(msg.get("epsilonDecaySteps", 20_000)),
            lr=float(msg.get("learningRate", 1e-3)),
            gamma=float(msg.get("gamma", 0.95)),
            seed=msg.get("seed"),
        )
        self.trainer = Trainer(env, agent)
        return {
            "type": "configured",
            "width": width,
            "height": height,
            "start": list(env.start),
            "goal": list(env.goal),
            "hunters": [list(c) for c in env.hunter_start],
            "shortestPath": env.shortest_path_length(),
            "maxStepsPerEpisode": env.max_steps,
        }

    def env_payload(self) -> Dict[str, Any]:
        """The maze, in the same shape the UI sends it."""
        assert self.trainer is not None
        env = self.trainer.env
        return {
            "width": env.width,
            "height": env.height,
            "start": list(env.start),
            "goal": list(env.goal),
            "walls": [list(c) for c in sorted(env.walls)],
            "hunters": [list(c) for c in env.hunter_start],
            "hunterChase": env.hunter_chase,
            "shaping": env.shaping,
            "epsilonDecaySteps": self.trainer.agent.eps_decay_steps,
        }

    def export_model(self) -> Dict[str, Any]:
        """Package the agent AND its maze into a .pt file, base64 for the socket.

        Saving the maze alongside the weights is what makes this useful. The
        network's input is a one-hot square number, so its weights only mean
        anything on the exact maze it learned - a file holding weights alone
        would be a puzzle piece with no puzzle.
        """
        if self.trainer is None:
            raise ValueError("train an agent before exporting one")

        blob = {
            "format": SAVE_FORMAT,
            "agent": self.trainer.agent.checkpoint(),
            "env": self.env_payload(),
            "episodes": self.trainer.episode,
        }
        buf = io.BytesIO()
        torch.save(blob, buf)
        raw = buf.getvalue()

        env = self.trainer.env
        return {
            "type": "model",
            "filename": "agent-{}x{}-{}steps.pt".format(
                env.width, env.height, self.trainer.agent.steps),
            "bytes": len(raw),
            "steps": self.trainer.agent.steps,
            "episodes": self.trainer.episode,
            "data": base64.b64encode(raw).decode("ascii"),
        }

    def _describe(self, env_payload: Dict[str, Any]) -> str:
        """Human wording for the maze a save file was trained on."""
        hunters = len(env_payload.get("hunters") or [])
        return "{}x{} grid with {}".format(
            env_payload.get("width"), env_payload.get("height"),
            "no hunters" if hunters == 0
            else "1 hunter" if hunters == 1
            else "{} hunters".format(hunters))

    def maze_difference(self, saved_env: Dict[str, Any]) -> Dict[str, Any]:
        """How the maze on screen differs from the one the agent learned."""
        assert self.trainer is not None
        env = self.trainer.env
        saved_walls = {tuple(c) for c in saved_env.get("walls") or []}
        saved_hunters = sorted(tuple(c) for c in saved_env.get("hunters") or [])
        return {
            "wallsAdded": len(set(env.walls) - saved_walls),
            "wallsRemoved": len(saved_walls - set(env.walls)),
            "startMoved": tuple(saved_env["start"]) != env.start,
            "goalMoved": tuple(saved_env["goal"]) != env.goal,
            "huntersMoved": saved_hunters != sorted(env.hunter_start),
        }

    def import_model(self, encoded: str, keep_maze: bool = False) -> Dict[str, Any]:
        """Load a saved agent.

        Normally this rebuilds the maze from the file as well. With
        `keep_maze` the maze on screen is left alone and only the weights are
        loaded, which is how you drop a trained agent into a maze it has never
        seen. That only works when the observation is the same shape, which
        means the same grid size and the same answer to "are there hunters".
        """
        try:
            raw = base64.b64decode(encoded or "", validate=True)
        except Exception:
            raise ValueError("that upload wasn\'t readable")
        if not raw:
            raise ValueError("that file is empty")
        if len(raw) > MAX_MODEL_BYTES:
            raise ValueError("that file is too big to be a saved agent")

        try:
            # weights_only=True matters: a .pt file is a Python pickle, and
            # loading an untrusted one without it can run arbitrary code.
            blob = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception:
            raise ValueError("that file isn\'t a saved agent")

        if not isinstance(blob, dict) or blob.get("format") != SAVE_FORMAT:
            raise ValueError("that file isn\'t a Reinforcement Learning Playground agent")

        saved_env = blob["env"]
        saved_obs = int(blob["agent"]["n_obs"])

        if keep_maze:
            if self.trainer is None:
                raise ValueError("draw a maze before loading an agent into it")

            env = self.trainer.env
            if saved_obs != env.n_obs:
                raise ValueError(
                    "this agent was trained on a {}, and the one on screen is a "
                    "{} - an agent can only move to a maze of the same size "
                    "with the same number of hunters".format(
                        self._describe(saved_env), self._describe(self.env_payload())))

            difference = self.maze_difference(saved_env)
            self.trainer.agent.load_checkpoint(blob["agent"])
            # Statistics from the old maze would be misleading here, so the
            # episode counter restarts while the weights carry over.
            self.trainer.episode = 0

            info = {
                "type": "transferred",
                "steps": self.trainer.agent.steps,
                "trainedOn": saved_env,
                "difference": difference,
            }
            info.update({
                k: v for k, v in self.configure_summary().items() if k != "type"
            })
            return info

        info = self.configure(saved_env)
        self.trainer.agent.load_checkpoint(blob["agent"])
        self.trainer.episode = int(blob.get("episodes", 0))

        info["type"] = "imported"
        info["walls"] = saved_env.get("walls", [])
        info["hunters"] = saved_env.get("hunters", [])
        info["steps"] = self.trainer.agent.steps
        return info

    def configure_summary(self) -> Dict[str, Any]:
        """The same shape `configure` replies with, for the current maze."""
        assert self.trainer is not None
        env = self.trainer.env
        return {
            "type": "configured",
            "width": env.width,
            "height": env.height,
            "start": list(env.start),
            "goal": list(env.goal),
            "hunters": [list(c) for c in env.hunter_start],
            "shortestPath": env.shortest_path_length(),
            "maxStepsPerEpisode": env.max_steps,
        }

    def begin(self, steps_per_sec: Optional[float]) -> None:
        """Mark the session busy. Must happen BEFORE the task is created.

        Setting this flag inside the task instead would be a race: a task that
        has been created but hasn't started yet would turn the flag back on
        after a "stop" had just turned it off, and then loop forever with the
        command handler stuck waiting for it.
        """
        self.steps_per_sec = steps_per_sec
        self.running = True

    async def stop(self) -> bool:
        """Ask the loop to finish and wait until it really has.

        Returns whether anything was actually running. A loop that winds down
        reports "idle" on its way out, so the caller uses this to avoid
        announcing it a second time.
        """
        self.running = False
        task, self.task = self.task, None
        if task is None:
            return False
        try:
            await task
        except asyncio.CancelledError:
            pass
        return True

    async def nap(self, seconds: float) -> None:
        """Sleep, but wake up early if someone pressed stop.

        At 1 step per second a plain sleep would leave the stop button feeling
        broken for up to a second, so we check in every 50ms instead.
        """
        deadline = time.monotonic() + seconds
        while self.running:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(remaining, SLEEP_SLICE))


async def run_training(session: Session, send: Sender, steps: Optional[int]) -> None:
    """The training loop, in either fast mode or watch mode.

    Fast mode (session.steps_per_sec is None) runs flat out, roughly 2000 steps
    a second, and sends no per-step frames - only episode statistics.

    Watch mode sleeps between steps and sends a frame for every move, so the
    user can see the agent learning.
    """
    trainer = session.trainer
    assert trainer is not None

    await send({
        "type": "status",
        "state": "training",
        "watching": session.steps_per_sec is not None,
    })

    pending_stats: Optional[Dict[str, Any]] = None
    last_stats_at = 0.0
    last_progress_at = 0.0
    i = 0

    try:
        while session.running and (steps is None or i < steps):
            event = trainer.train_step()
            i += 1
            now = time.monotonic()

            # Re-read the speed every step so the slider takes effect straight
            # away instead of only on the next run.
            rate = session.steps_per_sec
            if rate:
                await send(event)
                await session.nap(1.0 / rate)
            elif i % YIELD_EVERY == 0:
                # This matters more than it looks. A tight loop inside an async
                # function never lets the event loop run, so without this the
                # server couldn't read a "stop" command or flush any of the
                # messages below until the whole run finished - the page would
                # appear frozen.
                await asyncio.sleep(0)

            # Statistics arrive once per episode, which can be thousands of
            # times a second once the agent gets good. Throttle to ~20/sec and
            # keep the newest one so nothing important is lost.
            stats = event.get("stats")
            if stats is not None:
                pending_stats = stats
                if now - last_stats_at > 0.05:
                    await send(pending_stats)
                    pending_stats = None
                    last_stats_at = now

            if steps and now - last_progress_at > 0.2:
                last_progress_at = now
                await send({"type": "progress", "done": i, "total": steps})

    except (WebSocketDisconnect, RuntimeError):
        # The browser went away mid-run; just stop quietly.
        return
    finally:
        session.running = False

    if pending_stats is not None:
        await send(pending_stats)
    if steps:
        # Only fast runs have a finish line, so only they get a progress bar.
        await send({"type": "progress", "done": i, "total": steps})
    await send({"type": "status", "state": "idle"})


async def run_evaluation(session: Session, send: Sender) -> None:
    """Replay one episode with exploration off, streaming it move by move."""
    trainer = session.trainer
    assert trainer is not None

    await send({"type": "status", "state": "evaluating"})
    result = trainer.evaluate()

    try:
        hunter_path = result.get("hunterPath") or []
        for n, cell in enumerate(result["path"]):
            if not session.running:
                break
            frame = {
                "type": "frame",
                "agent": cell,
                "episode": trainer.episode,
                "stepInEpisode": n,
                "done": n == len(result["path"]) - 1 and result["success"],
            }
            if n < len(hunter_path) and hunter_path[n]:
                frame["hunters"] = hunter_path[n]
            await send(frame)
            await session.nap(1.0 / (session.steps_per_sec or 10))
    except (WebSocketDisconnect, RuntimeError):
        return
    finally:
        session.running = False

    await send(result)
    await send({"type": "status", "state": "idle"})


@app.get("/api/health")
def health() -> Dict[str, str]:
    """A plain endpoint to check the server is up without opening a socket."""
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(sock: WebSocket) -> None:
    await sock.accept()
    session = Session()

    async def send(msg: Dict[str, Any]) -> None:
        await sock.send_json(msg)

    try:
        while True:
            msg = await sock.receive_json()
            cmd = msg.get("cmd")

            # Changing the speed is the one command that doesn't interrupt the
            # run - that's the whole point of it, so handle it before the stop.
            # Exporting reads the network without touching it, so like
            # "speed" it doesn't interrupt a run in progress.
            if cmd == "export":
                try:
                    await send(session.export_model())
                except ValueError as exc:
                    await send({"type": "error", "message": str(exc)})
                continue

            if cmd == "speed":
                rate = float(msg.get("stepsPerSec") or 10)
                if session.steps_per_sec is not None:
                    # Ignore it during a fast run, where there is no speed to
                    # set; otherwise the slider would silently turn a 20000
                    # step background run into a slow animated one.
                    session.steps_per_sec = max(0.1, rate)
                continue

            # Any other command cancels whatever is currently running.
            was_running = await session.stop()

            try:
                if cmd in ("configure", "reset"):
                    if cmd == "reset" and session.trainer is None:
                        raise ValueError("configure a grid first")
                    await send(session.configure(msg))

                elif cmd == "import":
                    await send(session.import_model(
                        msg.get("data", ""), keep_maze=bool(msg.get("keepMaze"))))

                elif cmd == "stop":
                    # The loop already said "idle" as it wound down; only
                    # answer here if there was nothing to stop.
                    if not was_running:
                        await send({"type": "status", "state": "idle"})

                elif cmd == "train":
                    if session.trainer is None:
                        raise ValueError("configure a grid first")
                    steps = msg.get("steps")
                    if steps is not None:
                        steps = max(1, min(int(steps), MAX_STEPS))
                    sps = msg.get("stepsPerSec")
                    session.begin(float(sps) if sps else None)
                    session.task = asyncio.create_task(run_training(session, send, steps))

                elif cmd == "evaluate":
                    if session.trainer is None:
                        raise ValueError("configure a grid first")
                    session.begin(float(msg.get("stepsPerSec") or 10))
                    session.task = asyncio.create_task(run_evaluation(session, send))

                else:
                    raise ValueError("unknown command: {!r}".format(cmd))

            except (ValueError, KeyError, TypeError) as exc:
                # A bad grid (goal walled off, start on a wall, ...) should show
                # up in the UI as a message, not kill the connection.
                session.running = False
                await send({"type": "error", "message": str(exc)})

    except WebSocketDisconnect:
        pass
    finally:
        session.running = False
        if session.task is not None:
            session.task.cancel()
