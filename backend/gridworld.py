"""The grid world the agent moves around in.

Pure Python + NumPy. No PyTorch and no web server in here on purpose: this file
should be runnable and testable completely on its own.
"""

import random
from collections import deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# the four actions, and what each one adds to (x, y).
# y grows downward so that it matches the way the grid is drawn in the browser.
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
MOVES = [(0, -1), (0, 1), (-1, 0), (1, 0)]
ACTION_NAMES = ["up", "down", "left", "right"]
N_ACTIONS = 4

Coord = Tuple[int, int]


class GridWorld:
    """A maze with one start, one goal, blocking walls, and optional hunters.

    The interface is the usual reinnforcement learning one:

        obs = env.reset()
        obs, reward, done, truncated = env.step(action)

    `done` means the episode really ended - the agent either reached the goal
    or was caught. `truncated` means we gave up because the agent ran out of
    time (aka it went 512 steps without reaching the goal). The difference matters when the agent learns, so they're kept separate. Read `env.outcome` ("goal", "caught" or None) 
    to tell a win from a loss, since `done` is True for both.
    """

    def __init__(
        self,
        width: int,
        height: int,
        start: Coord,
        goal: Coord,
        walls: Sequence[Coord] = (),
        hunters: Sequence[Coord] = (),
        hunter_chase: float = 0.8,
        caught_penalty: float = 1.0,
        step_cost: float = 0.01,
        bump_cost: float = 0.01,
        goal_reward: float = 1.0,
        max_steps: Optional[int] = None,
        shaping: bool = True,
        shaping_scale: float = 0.05,
        gamma: float = 0.95,
    ):
        self.width = width
        self.height = height
        self.start: Coord = (int(start[0]), int(start[1]))
        self.goal: Coord = (int(goal[0]), int(goal[1]))
        self.walls: Set[Coord] = {(int(x), int(y)) for x, y in walls}

        # Where the hunters begin each episode. Empty means a plain maze, and
        # in that case the observation keeps its original one-plane shape so
        # agents saved before hunters existed still load.
        self.hunter_start: List[Coord] = [(int(x), int(y)) for x, y in hunters]
        self.hunter_chase = hunter_chase
        self.caught_penalty = caught_penalty

        # Breadth-first distances get reused constantly by the hunters, and
        # the walls never move, so they are worth caching.
        self._dist_cache: Dict[Coord, List[int]] = {}

        # Reward settings. Reaching the goal is worth +goal_reward; every step
        # costs a little (subtracting from overall reward) so that shorter paths score higher.
        self.step_cost = step_cost
        self.bump_cost = bump_cost
        self.goal_reward = goal_reward

        # How long an episode may run before we give up and start over.
        # Without this an early, flailing agent can wander for a very long time.
        self.max_steps = max_steps if max_steps is not None else 2 * width * height

        # Reward shaping (see _shaping_bonus below).
        self.shaping = shaping
        self.shaping_scale = shaping_scale
        self.gamma = gamma

        self._validate()
        self.reset()

    # ----------------------------------------------------------------- setup! :)

    # A bunch of error checking in validate, checking for various illegal
    # positions. 
    def _validate(self) -> None:
        for name, cell in (("start", self.start), ("goal", self.goal)):
            if not self.in_bounds(cell):
                raise ValueError("{} {} is outside the {}x{} grid".format(
                    name, cell, self.width, self.height))
            if cell in self.walls:
                raise ValueError("{} {} is on top of a wall".format(name, cell))
        if self.start == self.goal:
            raise ValueError("start and goal are the same cell")
        if self.shortest_path_length() is None:
            raise ValueError("the goal is walled off - no path from start to goal")
        for cell in self.hunter_start:
            if not self.in_bounds(cell):
                raise ValueError("hunter {} is outside the grid".format(cell))
            if cell in self.walls:
                raise ValueError("hunter {} is on top of a wall".format(cell))
            if cell == self.start:
                raise ValueError("a hunter can't start on top of the agent")

    def in_bounds(self, cell: Coord) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def is_blocked(self, cell: Coord) -> bool:
        return not self.in_bounds(cell) or cell in self.walls

    # ------------------------------------------------------------ the agent!

    def reset(self) -> np.ndarray:
        """Put everyone back at their starting squares and begin an episode."""
        self.pos: Coord = self.start
        self.hunter_pos: List[Coord] = list(self.hunter_start)
        self.t = 0
        self.outcome: Optional[str] = None
        return self.observe()

    def observe(self) -> np.ndarray:
        """Describe the current state as a vector the neural net can read.

        We use a "one-hot" vector: one slot per cell in the grid, all zeros
        except a single 1.0 marking where the agent is. It's a big input
        (256 numbers for a 16x16 grid) but it's the encoding small networks
        learn from most reliably.

        With hunters on the board a second plane of the same size is tacked
        on, marking where they are. The agent cannot learn to dodge something
        its eyes don't report, so this is not optional once hunters exist.
        """
        cells = self.width * self.height
        v = np.zeros(self.n_obs, dtype=np.float32)
        v[self.pos[1] * self.width + self.pos[0]] = 1.0
        for hx, hy in self.hunter_pos:
            v[cells + hy * self.width + hx] = 1.0
        return v

    @property
    def n_obs(self) -> int:
        """How many numbers `observe()` returns - the network's input size."""
        planes = 2 if self.hunter_start else 1
        return self.width * self.height * planes

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool]:
        """Move one square and return (observation, reward, done, truncated)."""
        dx, dy = MOVES[action]
        old_pos = self.pos
        target = (self.pos[0] + dx, self.pos[1] + dy)
        self.t += 1
        self.outcome = None

        # Walking into a wall or off the edge leaves the agent where it was.
        bumped = self.is_blocked(target)
        if not bumped:
            self.pos = target

        reached = self.pos == self.goal
        reward = self.goal_reward if reached else -self.step_cost
        if bumped:
            reward -= self.bump_cost

        # The shaping bonus has to be added on the winning move too, not just
        # the ordinary ones. Skipping it there quietly breaks the guarantee
        # that shaping can't change which policy is best.
        reward += self._shaping_bonus(old_pos, self.pos)

        if reached:
            self.outcome = "goal"
            return self.observe(), reward, True, False

        # Walking into a hunter is the same as being caught by one. Checking
        # here also covers the two swapping places: for that to happen the
        # hunter must have been standing on the square the agent just entered.
        if self.pos in self.hunter_pos:
            self.outcome = "caught"
            return self.observe(), reward - self.caught_penalty, True, False

        # Now the hunters take their turn
        if self.hunter_pos:
            self._move_hunters()
            if self.pos in self.hunter_pos:
                self.outcome = "caught"
                return self.observe(), reward - self.caught_penalty, True, False

        truncated = self.t >= self.max_steps
        return self.observe(), reward, False, truncated

# All of the following functions were generated primarily by Claude Code.
    def _move_hunters(self) -> None:
        """Each hunter steps toward the agent, or at random now and then.

        They follow breadth-first distance rather than straight-line distance,
        so a wall between hunter and agent makes them go around it instead of
        pressing uselessly against it.
        """
        field = self.distance_field(self.pos)

        for i, (hx, hy) in enumerate(self.hunter_pos):
            options = [(hx + mx, hy + my) for mx, my in MOVES]
            legal = [c for c in options if not self.is_blocked(c)]
            if not legal:
                continue

            # Shuffle first so ties aren't always broken in the same direction
            random.shuffle(legal)

            if random.random() < self.hunter_chase:
                self.hunter_pos[i] = min(
                    legal,
                    key=lambda c: (
                        field[c[1] * self.width + c[0]]
                        if field[c[1] * self.width + c[0]] >= 0
                        else 10 ** 9
                    ),
                )
            else:
                self.hunter_pos[i] = random.choice(legal)

    def distance_field(self, source: Coord) -> List[int]:
        """Steps from `source` to every reachable cell; -1 where unreachable."""
        cached = self._dist_cache.get(source)
        if cached is not None:
            return cached

        w, h = self.width, self.height
        dist = [-1] * (w * h)
        if not self.is_blocked(source):
            dist[source[1] * w + source[0]] = 0
            queue = deque([source])
            while queue:
                x, y = queue.popleft()
                here = dist[y * w + x]
                for mx, my in MOVES:
                    nx, ny = x + mx, y + my
                    if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in self.walls:
                        if dist[ny * w + nx] < 0:
                            dist[ny * w + nx] = here + 1
                            queue.append((nx, ny))

        # The agent revisits squares constantly, so this cache hits often. Cap
        # it so a long run on a big grid can't grow it without limit.
        if len(self._dist_cache) > 4096:
            self._dist_cache.clear()
        self._dist_cache[source] = dist
        return dist

    def _shaping_bonus(self, old_pos: Coord, new_pos: Coord) -> float:
        """A small nudge toward the goal, in the one form that is safe.

        Naively rewarding "you got closer to the goal" produces agents that
        press themselves against the wall nearest the goal forever. This is the
        potential-based version, F = gamma * phi(new) - phi(old), which is
        mathematically guaranteed not to change which policy is best - it only
        makes the good policy easier to find. (Ng, Harada & Russell, 1999.)
        """
        if not self.shaping:
            return 0.0
        phi_old = -self.shaping_scale * self._manhattan(old_pos, self.goal)
        phi_new = -self.shaping_scale * self._manhattan(new_pos, self.goal)
        return self.gamma * phi_new - phi_old

    @staticmethod
    def _manhattan(a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # ------------------------------------------------------------- utilities!

    def shortest_path_length(self) -> Optional[int]:
        """BFS for the best possible score.

        Returns the number of steps on the shortest route from start to goal,
        or None if the goal can't be reached. Useful for two things: rejecting
        impossible mazes, and judging how good the trained agent actually is. 
        Displayed in the graph of # of steps the agent took for commparison
        """
        seen = {self.start}
        queue = deque([(self.start, 0)])
        while queue:
            (x, y), dist = queue.popleft()
            if (x, y) == self.goal:
                return dist
            for dx, dy in MOVES:
                nxt = (x + dx, y + dy)
                if nxt not in seen and not self.is_blocked(nxt):
                    seen.add(nxt)
                    queue.append((nxt, dist + 1))
        return None

    def render(self) -> str:
        """Draw the grid as text, for debugging in the terminal."""
        rows: List[str] = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                cell = (x, y)
                if cell == self.pos:
                    row.append("A")
                elif cell in self.hunter_pos:
                    row.append("H")
                elif cell == self.goal:
                    row.append("G")
                elif cell == self.start:
                    row.append("s")
                elif cell in self.walls:
                    row.append("#")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)
