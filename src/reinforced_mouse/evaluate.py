"""Test a controller on labyrinths it has never seen: ``uv run mouse-evaluate``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ray.rllib.core.rl_module.rl_module import RLModule

from .env import MouseMazeEnv, make_env_cfg
from .render import save_gif
from .rollout import NetworkController, WallFollower, run

MODULE_PATH = Path("learner_group/learner/rl_module/default_policy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/default"), help="folder written by mouse-train")
    parser.add_argument("--baseline", action="store_true", help="test the hand-written wall follower instead")
    parser.add_argument("--labyrinths", type=int, default=1024, help="number of labyrinths, one attempt each")
    parser.add_argument("--turns", type=int, help="corners between start and target (default: as in training)")
    parser.add_argument("--dead-ends", type=int, help="dead ends per labyrinth (default: as in training)")
    parser.add_argument("--grid", type=int, help="cells per side (default: as in training)")
    parser.add_argument("--time-limit", type=float, default=60.0, help="seconds per attempt")
    parser.add_argument("--gif", type=Path, help="also draw six attempts into this file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = args.run / "maze.json"
    maze = json.loads(settings.read_text()) if settings.exists() else {}
    maze |= {name: getattr(args, name) for name in ("turns", "dead_ends", "grid") if getattr(args, name) is not None}

    if args.baseline:
        controller = WallFollower()
    else:
        controller = NetworkController(RLModule.from_checkpoint((args.run / "best" / MODULE_PATH).resolve()))
    env = MouseMazeEnv(
        make_env_cfg(
            args.labyrinths,
            evaluation=True,
            num_eval_mazes=args.labyrinths,
            maze=maze,
            episode_length_s=args.time_limit,
        )
    )
    rollout = run(env, controller)
    print(json.dumps(rollout.summary(), indent=2))
    if args.gif:
        # The first six, not the best six.
        print(save_gif(rollout, args.gif, list(np.arange(min(6, args.labyrinths)))))
    env.close()


if __name__ == "__main__":
    main()
