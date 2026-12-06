"""Train the mouse: ``uv run mouse-train``."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import ray
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_LEN_MEAN,
    EPISODE_RETURN_MEAN,
    LEARNER_RESULTS,
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
)

from .env import CRITIC_OBS_DIM, MouseMazeEnv, make_env_cfg
from .rllib_bridge import SUCCESS_RATE, make_ppo_config


SMOOTHING = 10
"""Iterations to average the success rate over, to pick the best checkpoint and to stop early."""


def create_env(config: dict[str, Any]) -> MouseMazeEnv:
    """Environment creator for RLlib. Keys are the arguments of :func:`make_env_cfg`."""
    return MouseMazeEnv(make_env_cfg(**config))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/default"), help="output folder")
    parser.add_argument("--num-envs", type=int, default=1024, help="mice that are simulated in parallel")
    parser.add_argument("--iterations", type=int, default=1000, help="training iterations")
    parser.add_argument("--horizon", type=int, default=32, help="control steps per environment and iteration")
    parser.add_argument("--turns", type=int, default=15, help="corners between start and target")
    parser.add_argument("--dead-ends", type=int, default=3, help="dead ends per labyrinth")
    parser.add_argument("--grid", type=int, default=6, help="cells per side of the labyrinth")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="iterations between checkpoints")
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    parser.add_argument("--stop-at-success", type=float, default=1.1, help="stop once the success rate gets this high")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    maze = {"grid": args.grid, "turns": args.turns, "dead_ends": args.dead_ends}
    (run / "maze.json").write_text(json.dumps(maze))

    ray.init(num_gpus=1, include_dashboard=False, log_to_driver=False)
    config = make_ppo_config(
        create_env, CRITIC_OBS_DIM, args.num_envs, env_config={"maze": maze}, horizon=args.horizon, seed=args.seed
    )
    algo = config.build_algo()
    if args.resume:
        algo.restore_from_path(str(args.resume.resolve()))

    # Success can drop again late in training, so the best network is kept besides the latest one.
    recent, best = deque(maxlen=SMOOTHING), 0.0
    start = time.time()
    with open(run / "progress.csv", "a", newline="") as file:
        log = csv.writer(file)
        if file.tell() == 0:
            log.writerow(["iteration", "env_steps", "seconds", "success_rate", "return", "seconds_per_episode", "entropy", "kl"])
        for iteration in range(1, args.iterations + 1):
            result = algo.train()
            sampled, learned = result[ENV_RUNNER_RESULTS], result[LEARNER_RESULTS]["default_policy"]
            steps, elapsed = int(sampled[NUM_ENV_STEPS_SAMPLED_LIFETIME]), time.time() - start
            success = sampled.get(SUCCESS_RATE, float("nan"))
            # Until the first attempts run out of time, only the successful ones have ended.
            if (iteration - 1) * args.horizon >= algo.env_runner.env.max_episode_length and not math.isnan(success):
                recent.append(success)
            average = sum(recent) / len(recent) if recent else 0.0
            episode_seconds = sampled.get(EPISODE_LEN_MEAN, float("nan")) * algo.env_runner.env.step_dt
            row = [success, sampled.get(EPISODE_RETURN_MEAN, float("nan")), episode_seconds]
            row += [float(learned["entropy"]), float(learned["mean_kl_loss"])]
            log.writerow([iteration, steps, round(elapsed, 1), *(round(value, 5) for value in row)])
            file.flush()
            if iteration % 10 == 0 or iteration == 1:
                print(
                    f"iteration {iteration:5d} | {steps / 1e6:7.2f}M steps | {elapsed / 60:5.1f} min | "
                    f"success {row[0]:6.1%} | return {row[1]:7.2f} | episode {row[2]:5.1f} s | "
                    f"entropy {row[3]:6.2f} | kl {row[4]:.4f}",
                    flush=True,
                )
            good_enough = len(recent) == SMOOTHING and average >= args.stop_at_success
            finished = iteration == args.iterations or good_enough
            if finished or iteration % args.checkpoint_every == 0:
                algo.save_to_path(str(run / "checkpoint"))
                if average >= best:
                    best = average
                    algo.save_to_path(str(run / "best"))
                    print(f"Best so far: iteration {iteration}, success {average:.1%}", flush=True)
            if finished:
                break
    print(f"Checkpoint: {run / 'checkpoint'}, best: {run / 'best'}")
    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
