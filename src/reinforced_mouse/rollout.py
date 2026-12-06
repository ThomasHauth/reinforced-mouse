"""Runs a controller once through every labyrinth and records what happened."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .env import MouseMazeEnv
from .maze import Maze
from .module import MouseModule


class Controller(Protocol):
    """Maps the policy observation (touch bits and last wheel commands) to wheel speeds."""

    def reset(self, num_envs: int, device: torch.device | str) -> None: ...

    def __call__(self, obs: torch.Tensor) -> torch.Tensor: ...


class NetworkController:
    """The trained network, without exploration noise."""

    def __init__(self, module: MouseModule):
        self.module = module

    def reset(self, num_envs, device):
        self.module.to(device).eval()
        self.hidden = torch.zeros(num_envs, self.module.hidden_size, device=device)

    def __call__(self, obs):
        action, self.hidden = self.module.act(obs, self.hidden)
        return action


class WallFollower:
    """Hand-written baseline: follow the right-hand wall by bumping along it.

    It curves gently to the right until something touches, then turns left for a moment: a little after
    a touch on the right, a lot after a touch in the centre or on the left.
    """

    def __init__(self, curve: float = 0.55, short_turn: int = 2, long_turn: int = 5):
        self.curve, self.short_turn, self.long_turn = curve, short_turn, long_turn

    def reset(self, num_envs, device):
        self.turning = torch.zeros(num_envs, dtype=torch.long, device=device)

    def __call__(self, obs):
        left, centre, right = (obs[:, i] > 0.5 for i in range(3))
        self.turning = (self.turning - 1).clamp(min=0)
        self.turning = torch.where(right, self.turning.clamp(min=self.short_turn), self.turning)
        self.turning = torch.where(left | centre, self.turning.clamp(min=self.long_turn), self.turning)
        curve = torch.tensor([1.0, self.curve], device=obs.device)
        turn_left = torch.tensor([-0.5, 0.5], device=obs.device)
        return torch.where((self.turning > 0)[:, None], turn_left, curve)


@dataclass
class Rollout:
    """One episode per labyrinth. Arrays are indexed by labyrinth, then by control step."""

    mazes: list[Maze]
    success: np.ndarray
    steps: np.ndarray
    """Length of each episode in control steps."""
    position: np.ndarray
    heading: np.ndarray
    touch: np.ndarray
    step_dt: float

    @property
    def success_rate(self) -> float:
        return float(self.success.mean())

    def summary(self) -> dict[str, float]:
        seconds = self.steps[self.success] * self.step_dt
        return {
            "labyrinths": len(self.mazes),
            "success_rate": self.success_rate,
            "median_seconds_to_target": float(np.median(seconds)) if len(seconds) else float("nan"),
            "p90_seconds_to_target": float(np.percentile(seconds, 90)) if len(seconds) else float("nan"),
        }


@torch.no_grad()
def run(env: MouseMazeEnv, controller: Controller) -> Rollout:
    """Let the controller try labyrinth ``i`` in environment ``i``, once."""
    if not env.cfg.evaluation:
        raise ValueError("Use an environment created with evaluation=True.")
    n = env.num_envs
    obs, _ = env.reset()
    controller.reset(n, env.device)
    running = torch.ones(n, dtype=torch.bool, device=env.device)
    success, steps = torch.zeros_like(running), torch.zeros(n, dtype=torch.long, device=env.device)
    frames = []
    while running.any():
        position, heading = env.planar_pose()
        frames.append((position.clone(), heading.clone(), obs["policy"][:, :3].clone()))
        obs, _, terminated, truncated, _ = env.step(controller(obs["policy"]))
        done = terminated | truncated
        success |= running & env.reached_target
        steps += running
        running &= ~done
    position, heading, touch = (torch.stack(column, dim=1).cpu().numpy() for column in zip(*frames))
    return Rollout(
        mazes=[env.mazes.pool.mazes[i] for i in env.maze_ids.tolist()],
        success=success.cpu().numpy(),
        steps=steps.cpu().numpy(),
        position=position,
        heading=heading,
        touch=touch,
        step_dt=env.step_dt,
    )
