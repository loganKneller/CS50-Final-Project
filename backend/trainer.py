"""Glues the environment and the agent together.

The important design choice here is that training advances exactly one step at
a time, through `train_step()`. That lets the same code serve two very
different needs: a command line script can call it in a tight loop and finish
50,000 steps in seconds, while the web server can call it once every 100ms and
stream each move to the browser.
"""

from collections import deque
from typing import Any, Deque, Dict, List, Optional

from agent import DQNAgent
from gridworld import ACTION_NAMES, GridWorld

WINDOW = 100  # how many recent episodes the rolling averages cover


class Trainer:
    def __init__(self, env: GridWorld, agent: DQNAgent):
        self.env = env
        self.agent = agent

        self.obs = env.reset()
        self.episode = 0
        self.total_steps = 0

        # Stats for the episode currently in progress.
        self.ep_reward = 0.0
        self.ep_len = 0

        # Rolling windows, so the numbers we report aren't pure noise.
        self.recent_success: Deque[float] = deque(maxlen=WINDOW)
        self.recent_length: Deque[int] = deque(maxlen=WINDOW)
        self.recent_reward: Deque[float] = deque(maxlen=WINDOW)

        # One entry per finished episode - this is what the charts will plot.
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------ training

    def train_step(self) -> Dict[str, Any]:
        """Advance training by exactly one environment step."""
        action = self.agent.act(self.obs)
        next_obs, reward, done, truncated = self.env.step(action)

        # Note `done` and not `done or truncated`. Running out of time doesn't
        # mean the future is worthless, and telling the agent otherwise teaches
        # it that the world ends at the step limit.
        self.agent.remember(self.obs, action, reward, next_obs, float(done))
        self.agent.learn()

        self.obs = next_obs
        self.total_steps += 1
        self.ep_reward += reward
        self.ep_len += 1

        event: Dict[str, Any] = {
            "type": "frame",
            "agent": list(self.env.pos),
            "action": action,
            "reward": round(reward, 4),
            "done": done,
            "episode": self.episode,
            "stepInEpisode": self.ep_len,
        }

        if done or truncated:
            event["stats"] = self._finish_episode(success=done)

        return event

    def _finish_episode(self, success: bool) -> Dict[str, Any]:
        self.recent_success.append(1.0 if success else 0.0)
        self.recent_length.append(self.ep_len)
        self.recent_reward.append(self.ep_reward)

        stats = {
            "type": "stats",
            "episode": self.episode,
            "totalSteps": self.total_steps,
            "epsilon": round(self.agent.epsilon, 4),
            "success": success,
            "length": self.ep_len,
            "reward": round(self.ep_reward, 3),
            "successRate": round(sum(self.recent_success) / len(self.recent_success), 3),
            "avgLength": round(sum(self.recent_length) / len(self.recent_length), 1),
            "avgReward": round(sum(self.recent_reward) / len(self.recent_reward), 3),
        }
        self.history.append(stats)

        self.episode += 1
        self.ep_reward = 0.0
        self.ep_len = 0
        self.obs = self.env.reset()
        return stats

    # ---------------------------------------------------------- evaluating

    def evaluate(self, max_steps: Optional[int] = None) -> Dict[str, Any]:
        """Watch the agent play one episode with exploration switched off.

        Nothing is learned here, and the training episode in progress is left
        undisturbed - we save and restore the environment's state around it.
        """
        saved_pos, saved_t = self.env.pos, self.env.t
        limit = max_steps if max_steps is not None else self.env.max_steps

        obs = self.env.reset()
        path = [list(self.env.pos)]
        actions: List[str] = []
        total = 0.0
        success = False

        for _ in range(limit):
            action = self.agent.act(obs, greedy=True)
            obs, reward, done, truncated = self.env.step(action)
            path.append(list(self.env.pos))
            actions.append(ACTION_NAMES[action])
            total += reward
            if done:
                success = True
                break
            if truncated:
                break

        self.env.pos, self.env.t = saved_pos, saved_t
        self.obs = self.env.observe()

        return {
            "type": "evaluation",
            "success": success,
            "steps": len(path) - 1,
            "optimal": self.env.shortest_path_length(),
            "reward": round(total, 3),
            "path": path,
            "actions": actions,
        }
