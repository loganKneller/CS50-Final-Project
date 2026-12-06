"""The learning agent: a small PyTorch network trained with DQN.

Knows nothing about grids or web servers. It is handed observation vectors and
rewards, and it returns actions.
"""

import random
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """Takes an observation, returns one score ("Q value") per action.

    The Q value is the agent's estimate of "how much total reward will I end up
    with if I take this action here and play well afterwards". Picking the
    highest-scoring action is the whole policy.
    """

    def __init__(self, n_obs: int, n_actions: int = 4, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """This remembers past transitions so each one can be learned from,many times.

    Learning from consecutive steps directly doesn't work very well - they're too
    similar to each other. So, storing them and training on random mixes from the
    past is one of the two tricks that made DQN work.
    """

    def __init__(self, capacity: int = 20_000):
        self.buf: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=capacity
        )

    # push was written by Claude Code.
    def push(self, obs, action, reward, next_obs, done) -> None:
        self.buf.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            torch.from_numpy(np.stack(obs)),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.from_numpy(np.stack(next_obs)),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buf)

# DQNAgent was written in part by Claude Code. The default values (i.e, number of hidden values) were suggested by it as well.
class DQNAgent:
    def __init__(
        self,
        n_obs: int,
        n_actions: int = 4,
        hidden: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.95,
        buffer_size: int = 20_000,
        batch_size: int = 64,
        warmup: int = 500,
        train_every: int = 1,
        target_sync: int = 500,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 20_000,
        seed: Optional[int] = None,
    ):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.n_obs = n_obs
        self.n_actions = n_actions
        self.hidden = hidden

        # The network we train, and a frozen copy of it (see learn()).
        self.q = QNetwork(n_obs, n_actions, hidden)
        self.target = QNetwork(n_obs, n_actions, hidden)
        self.target.load_state_dict(self.q.state_dict())

        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)

        self.gamma = gamma
        self.batch_size = batch_size
        self.warmup = warmup
        self.train_every = train_every
        self.target_sync = target_sync
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps

        self.steps = 0  # how many environment steps we've trained on

    # ------------------------------------------------------------- acting

    @property
    def epsilon(self) -> float:
        """This describes how often to move at random instead of using the network. Look up "epsilon greedy policy reinforcement learning" if you'd like to learn more!

        Starts near 1.0 (all random, since an untrained network's opinion is
        worthless) and decays to a small floor, so the agent keeps trying the
        occasional new thing instead of locking into the first route it finds. Simply put, it explores new possibilities much more often at the start, but starts relying more on its own judgement as the simulation progesses!
        """
        frac = min(1.0, self.steps / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """Pick an action. `greedy=True` turns exploration off, for evaluation."""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            q_values = self.q(torch.from_numpy(obs).unsqueeze(0))
        return int(q_values.argmax(dim=1).item())

    def remember(self, obs, action, reward, next_obs, done) -> None:
        self.buffer.push(obs, action, reward, next_obs, done)

    # ----------------------------------------------------------- learning

    def learn(self) -> Optional[float]:
        """One gradient step. Returns the loss, or None (if we skipped)."""
        self.steps += 1

        if len(self.buffer) < max(self.warmup, self.batch_size):
            return None
        if self.steps % self.train_every != 0:
            return None

        obs, actions, rewards, next_obs, dones = self.buffer.sample(self.batch_size)

        # What the network currently predicts for the action we actually took.
        predicted = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        # What it should have predicted: the reward we got, plus the discounted
        # value of wherever we ended up. Terminal states have no future, hence
        # the (1 - dones). This uses the frozen `target` copy rather than `q`
        # itself - chasing a target that moves every step makes training
        # unstable, so we only sync the copy every `target_sync` steps.
        with torch.no_grad():
            best_next = self.target(next_obs).max(dim=1).values
            wanted = rewards + self.gamma * best_next * (1.0 - dones)

        # Huber loss rather than plain squared error: it cares less about rare
        # huge mistakes, which keeps early training from blowing up.
        # Claude Code recommended using Huber Loss: I was originally going to 
        loss = F.smooth_l1_loss(predicted, wanted)

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        if self.steps % self.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())

        return float(loss.item())

    # ------------------------------------------------------- save and load

    def checkpoint(self) -> Dict[str, Any]:
        """Everything needed to rebuild this agent later."""
        return {
            "format": "rl-playground-v1",
            "n_obs": self.n_obs,
            "n_actions": self.n_actions,
            "hidden": self.hidden,
            "steps": self.steps,
            "state_dict": self.q.state_dict(),
        }

    def load_checkpoint(self, data: Dict[str, Any]) -> None:
        if data.get("format") != "rl-playground-v1":
            raise ValueError("not a Reinforcement Learning Playground model file")
        if data["n_obs"] != self.n_obs:
            raise ValueError(
                "this model was trained on a {}-cell grid, but the current grid "
                "has {} cells".format(data["n_obs"], self.n_obs)
            )
        self.q.load_state_dict(data["state_dict"])
        self.target.load_state_dict(self.q.state_dict())
        self.steps = data.get("steps", 0)

    def save(self, path: str) -> None:
        torch.save(self.checkpoint(), path)

    def load(self, path: str) -> None:
        # weights_only=True matters: a .pt file is a Python pickle, and loading
        # an untrusted one without this can run arbitrary code on the machine.
        self.load_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
