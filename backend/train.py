"""Train an agent from the command line, with no web server involved.

    ./venv/bin/python train.py --maze zigzag --steps 60000

This is the quickest way to tell whether the reinforcement learning itself is
working. If the success rate here doesn't climb toward 1.0, no amount of
frontend work will help.
"""

import argparse
import time
from typing import List, Tuple

from agent import DQNAgent
from gridworld import GridWorld
from trainer import Trainer

Coord = Tuple[int, int]


def build_walls(kind: str, w: int, h: int) -> List[Coord]:
    """A few preset mazes to test against."""
    if kind == "empty":
        return []

    if kind == "simple":
        # One vertical wall with a gap at the bottom.
        x = w // 2
        return [(x, y) for y in range(0, h - 2)]

    if kind == "zigzag":
        # Three walls with gaps on alternating sides, forcing a long detour.
        walls: List[Coord] = []
        for i, x in enumerate(range(w // 4, w, max(1, w // 4))):
            if x >= w:
                break
            if i % 2 == 0:
                walls += [(x, y) for y in range(0, h - 3)]      # gap at bottom
            else:
                walls += [(x, y) for y in range(3, h)]          # gap at top
        return walls

    raise ValueError("unknown maze: {}".format(kind))


def pick_hunters(n: int, w: int, h: int, walls, start, goal) -> List[Coord]:
    """Spread n hunters over free squares, away from where the agent starts."""
    taken = set(walls) | {start, goal}
    corners = [(w - 1, 0), (0, h - 1), (w // 2, h // 2), (w - 1, h // 2), (0, h // 2)]
    chosen: List[Coord] = []
    for cell in corners:
        if len(chosen) == n:
            break
        if cell not in taken:
            chosen.append(cell)
            taken.add(cell)
    return chosen


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=16, help="grid is size x size")
    p.add_argument("--maze", default="simple", choices=["empty", "simple", "zigzag"])
    p.add_argument("--steps", type=int, default=40_000, help="environment steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-shaping", action="store_true", help="turn off reward shaping")
    p.add_argument("--hunters", type=int, default=0, help="how many hunters chase the agent")
    p.add_argument("--chase", type=float, default=0.8, help="how often a hunter moves toward the agent")
    p.add_argument("--every", type=int, default=25, help="print every N episodes")
    args = p.parse_args()

    n = args.size
    walls = build_walls(args.maze, n, n)
    hunters = pick_hunters(args.hunters, n, n, walls, (0, 0), (n - 1, n - 1))
    env = GridWorld(
        width=n,
        height=n,
        start=(0, 0),
        goal=(n - 1, n - 1),
        walls=walls,
        hunters=hunters,
        hunter_chase=args.chase,
        shaping=not args.no_shaping,
    )
    agent = DQNAgent(
        n_obs=env.n_obs,
        eps_decay_steps=args.steps // 2,
        seed=args.seed,
    )
    trainer = Trainer(env, agent)

    print(env.render())
    print("\n{}x{} '{}' maze - shortest possible path is {} steps".format(
        n, n, args.maze, env.shortest_path_length()))
    print("training for {} steps (shaping {}, {} hunters chasing {:.0%} of the time)\n".format(
        args.steps, "off" if args.no_shaping else "on", len(hunters), args.chase))

    header = "{:>7} {:>8} {:>8} {:>9} {:>8} {:>9} {:>8}".format(
        "episode", "steps", "epsilon", "success%", "caught%", "avg len", "avg rwd")
    print(header)
    print("-" * len(header))

    started = time.time()
    last_reported = -1

    for _ in range(args.steps):
        event = trainer.train_step()
        stats = event.get("stats")
        if stats and stats["episode"] % args.every == 0 and stats["episode"] != last_reported:
            last_reported = stats["episode"]
            print("{:>7} {:>8} {:>8.3f} {:>8.0f}% {:>7.0f}% {:>9.1f} {:>8.2f}".format(
                stats["episode"], stats["totalSteps"], stats["epsilon"],
                stats["successRate"] * 100, stats["captureRate"] * 100,
                stats["avgLength"], stats["avgReward"]))

    elapsed = time.time() - started
    print("\nfinished {} steps in {:.1f}s ({:.0f} steps/sec)".format(
        args.steps, elapsed, args.steps / elapsed))

    # Now watch it play properly, with the random exploration switched off.
    result = trainer.evaluate()
    print("\ngreedy run: {} in {} steps (shortest possible: {})".format(
        {"goal": "REACHED THE GOAL", "caught": "CAUGHT BY A HUNTER"}.get(
            result["outcome"], "ran out of time"),
        result["steps"], result["optimal"]))

    if result["success"]:
        route = {tuple(c) for c in result["path"]}
        for y in range(env.height):
            row = []
            for x in range(env.width):
                cell = (x, y)
                if cell == env.start:
                    row.append("s")
                elif cell == env.goal:
                    row.append("G")
                elif cell in env.walls:
                    row.append("#")
                elif cell in route:
                    row.append("o")
                else:
                    row.append(".")
            print(" ".join(row))


if __name__ == "__main__":
    main()
