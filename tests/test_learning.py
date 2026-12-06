"""Tests of the network and the RLlib bridge. They run on the CPU and need no simulator."""

import gymnasium as gym
import numpy as np
import pytest
import ray
import torch
from ray.rllib.core.columns import Columns

from reinforced_mouse.module import CRITIC_OBS, EPISODE_START, MouseModule
from reinforced_mouse.rllib_bridge import SUCCESS_RATE, generalized_advantages, make_ppo_config


class RecallEnv:
    """Stand-in for Isaac Lab that can only be solved with memory.

    A bit is shown in the first step only. In every later step, the action must have the same sign.
    """

    device = "cpu"
    step_dt = 0.05
    max_episode_length = 8

    def __init__(self, config):
        self.num_envs = config["num_envs"]
        box = gym.spaces.Box(-np.inf, np.inf, (5,), np.float32)
        self.single_observation_space = gym.spaces.Dict({"policy": box})
        self.single_action_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
        # As in Isaac Lab, the batched observation space covers the policy input only.
        self.observation_space = gym.vector.utils.batch_space(box, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.bit = torch.zeros(self.num_envs)
        self.reached_target = torch.zeros(self.num_envs, dtype=torch.bool)
        self.correct = torch.zeros(self.num_envs)

    def _observe(self):
        policy = torch.zeros(self.num_envs, 5)
        policy[:, 0] = torch.where(self.episode_length_buf == 0, self.bit, 0.0)
        clock = self.episode_length_buf / self.max_episode_length
        return {"policy": policy, "critic": torch.stack((self.bit, clock, self.correct / 8), dim=-1)}

    def _new_episodes(self, mask):
        self.bit = torch.where(mask, torch.randint(0, 2, mask.shape) * 2.0 - 1.0, self.bit)
        self.episode_length_buf[mask] = 0
        self.correct[mask] = 0

    def reset(self):
        self._new_episodes(torch.ones(self.num_envs, dtype=torch.bool))
        return self._observe(), {}

    def step(self, actions):
        right = (actions[:, 0] * self.bit > 0).float()
        self.correct += right
        self.episode_length_buf += 1
        truncated = self.episode_length_buf >= self.max_episode_length
        self.reached_target = truncated & (self.correct >= 7)
        extras = {"final_obs": self._observe()}
        self._new_episodes(truncated)
        return self._observe(), right, torch.zeros_like(truncated), truncated, extras

    def close(self):
        pass


@pytest.fixture(scope="module")
def ray_session():
    ray.init(num_cpus=2, num_gpus=0, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()


def make_module(hidden_size=16):
    box = gym.spaces.Box(-np.inf, np.inf, (5,), np.float32)
    config = {"critic_obs_dim": 3, "hidden_size": hidden_size}
    return MouseModule(observation_space=box, action_space=gym.spaces.Box(-1, 1, (2,)), model_config=config)


def test_advantages_match_the_definition():
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    values = torch.tensor([[0.5, 0.4, 0.3, 0.2]])
    dones = torch.tensor([[False, True, False, False]])
    gamma, lam = 0.9, 0.8
    result = generalized_advantages(rewards, values, torch.tensor([10.0]), dones, gamma, lam)[0]
    last = 4 + gamma * 10 - 0.2
    third = 3 + gamma * 0.2 - 0.3 + gamma * lam * last
    second = 2 - 0.4  # the episode ends here, so nothing after it counts
    first = 1 + gamma * 0.4 - 0.5 + gamma * lam * second
    torch.testing.assert_close(result, torch.tensor([first, second, third, last]))


def test_memory_is_wiped_at_episode_starts():
    module = make_module()
    obs, hidden = torch.randn(4, 6, 5), torch.randn(4, 16)
    starts = torch.zeros(4, 6, dtype=torch.bool)
    starts[:, 3] = True
    whole = module._forward({Columns.OBS: obs, Columns.STATE_IN: {"h": hidden}, EPISODE_START: starts})
    fresh = module._forward({Columns.OBS: obs[:, 3:], Columns.STATE_IN: {"h": torch.zeros(4, 16)}})
    torch.testing.assert_close(whole[Columns.ACTION_DIST_INPUTS][:, 3:], fresh[Columns.ACTION_DIST_INPUTS])


def test_stepwise_and_sequence_forward_agree():
    module = make_module()
    obs, hidden = torch.randn(4, 6, 5), torch.zeros(4, 16)
    sequence = module._forward({Columns.OBS: obs, Columns.STATE_IN: {"h": hidden}})[Columns.ACTION_DIST_INPUTS]
    for t in range(6):
        action, hidden = module.act(obs[:, t], hidden)
        torch.testing.assert_close(action, sequence[:, t, :2].clamp(-1, 1))


def test_actor_ignores_privileged_input():
    module = make_module()
    batch = {Columns.OBS: torch.randn(2, 3, 5), Columns.STATE_IN: {"h": torch.zeros(2, 16)}}
    a = module._forward({**batch, CRITIC_OBS: torch.randn(2, 3, 3)})[Columns.ACTION_DIST_INPUTS]
    b = module._forward({**batch, CRITIC_OBS: torch.randn(2, 3, 3)})[Columns.ACTION_DIST_INPUTS]
    torch.testing.assert_close(a, b)


def test_rllib_learns_a_memory_task_and_restores_checkpoints(ray_session, tmp_path):
    config = make_ppo_config(RecallEnv, critic_obs_dim=3, num_envs=256, horizon=16, num_gpus=0)
    config.training(lr=2e-3)
    algo = config.build_algo()
    for _ in range(60):
        result = algo.train()
    sampled = result["env_runners"]
    # Guessing gets 4 of 8 steps right. More than 7 needs the bit from the first step.
    assert sampled["episode_return_mean"] > 7.0
    assert sampled["num_env_steps_sampled_lifetime"] == 60 * 256 * 16
    assert sampled[SUCCESS_RATE] > 0.8

    path = algo.save_to_path(str(tmp_path / "checkpoint"))
    expected = {name: value.clone() for name, value in algo.env_runner.module.state_dict().items()}
    algo.stop()
    restored = config.copy(copy_frozen=False).build_algo()
    restored.restore_from_path(path)
    for name, value in restored.env_runner.module.state_dict().items():
        torch.testing.assert_close(value, expected[name])
    restored.train()
    restored.stop()
