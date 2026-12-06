"""Connects Isaac Lab to Ray RLlib.

Isaac Lab steps thousands of environments at once and keeps all data on the GPU. RLlib's default
sampling creates a Python episode object per environment and goes through NumPy, which would be the
bottleneck by far. Isaac Lab ships no RLlib integration, so this module provides one with three parts:

:class:`IsaacLabEnvRunner`
    Owns the environment, collects fixed-length rollouts as GPU tensors, and computes advantages.
:class:`SequencePPOLearner`
    RLlib's PPO learner with its original loss. Only the minibatch iterator is replaced, so that it
    shuffles whole sequences on the GPU.
:class:`IsaacLabPPO`
    RLlib's PPO with a training step that passes the tensors from one to the other.

Simulation and learning share one process and one GPU, so use ``num_env_runners=0`` and
``num_learners=0``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core import COMPONENT_RL_MODULE, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.env import INPUT_ENV_SINGLE_SPACES, INPUT_ENV_SPACES
from ray.rllib.env.env_runner import EnvRunner
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.checkpoints import Checkpointable
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    ENV_RUNNER_SAMPLING_TIMER,
    EPISODE_LEN_MEAN,
    EPISODE_RETURN_MEAN,
    LEARNER_RESULTS,
    LEARNER_UPDATE_TIMER,
    NUM_ENV_STEPS_SAMPLED,
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
    NUM_EPISODES,
    SYNCH_WORKER_WEIGHTS_TIMER,
    TIMERS,
)
from ray.tune.registry import ENV_CREATOR, _global_registry, register_env

from .module import CRITIC_OBS, EPISODE_START, MouseModule

SUCCESS_RATE = "success_rate"
ENV_NAME = "isaac-lab"


def generalized_advantages(
    rewards: torch.Tensor, values: torch.Tensor, last_values: torch.Tensor, dones: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """Generalized advantage estimation over tensors of shape (B, T).

    ``dones`` marks steps after which the episode was over, for whatever reason. Rewards of steps that
    ended in a timeout must already include the discounted value of the state they stopped in.
    """
    advantages = torch.zeros_like(rewards)
    advantage, following = torch.zeros_like(last_values), last_values
    for t in reversed(range(rewards.shape[1])):
        alive = (~dones[:, t]).float()
        delta = rewards[:, t] + gamma * following * alive - values[:, t]
        advantage = delta + gamma * lam * alive * advantage
        advantages[:, t] = advantage
        following = values[:, t]
    return advantages


class IsaacLabEnvRunner(EnvRunner, Checkpointable):
    """Collects GPU rollouts from a vectorized Isaac Lab environment."""

    def __init__(self, *, config, **kwargs):
        super().__init__(config=config, **kwargs)
        self.module: MouseModule | None = None
        self._weights_seq_no = 0
        self.make_env()
        self.make_module()
        self._start_episodes()

    # -- setup --------------------------------------------------------------------------------------

    def make_env(self) -> None:
        if self.env is not None:
            self.env.close()
        create_env = _global_registry.get(ENV_CREATOR, self.config.env)
        self.env = create_env(
            {**self.config.env_config, "num_envs": self.config.num_envs_per_env_runner, "seed": self._seed or 0}
        )
        self.num_envs = self.env.num_envs
        self.device = torch.device(self.env.device)

    def make_module(self) -> None:
        spec = self.config.get_rl_module_spec(spaces=self.get_spaces(), inference_only=False)
        self.module = spec.build().to(self.device)

    def get_spaces(self) -> dict[str, tuple[gym.Space, gym.Space]]:
        single = (self.env.single_observation_space["policy"], self.env.single_action_space)
        return {
            INPUT_ENV_SPACES: (self.env.observation_space, self.env.action_space),
            INPUT_ENV_SINGLE_SPACES: single,
            DEFAULT_MODULE_ID: single,
        }

    def _start_episodes(self) -> None:
        self._obs, _ = self.env.reset()
        # Spread the episode clocks, or all environments would time out in the same step.
        self.env.episode_length_buf[:] = torch.randint_like(self.env.episode_length_buf, self.env.max_episode_length)
        self._hidden = torch.zeros(self.num_envs, self.module.hidden_size, device=self.device)
        self._starts = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        # The first episode of each environment has a wrong clock and is left out of the metrics.
        self._counts = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._returns = torch.zeros(self.num_envs, device=self.device)
        self._lengths = torch.zeros(self.num_envs, device=self.device)

    # -- sampling -----------------------------------------------------------------------------------

    @torch.no_grad()
    def sample(self, **kwargs) -> dict[str, Any]:
        """Collect ``rollout_fragment_length`` steps from every environment.

        Returns a train batch of one sequence per environment: tensors of shape (B, T, ...), and the
        memory of the network at the start of each sequence.
        """
        horizon = int(self.config.rollout_fragment_length)
        gamma = self.config.gamma
        columns: dict[str, list[torch.Tensor]] = {}
        initial_hidden = self._hidden.clone()
        finished = []

        for _ in range(horizon):
            obs, critic_obs, starts = self._obs["policy"], self._obs["critic"], self._starts
            out = self.module.forward_exploration(
                {
                    Columns.OBS: obs.unsqueeze(1),
                    Columns.STATE_IN: {"h": self._hidden},
                    EPISODE_START: starts.unsqueeze(1),
                }
            )
            logits = out[Columns.ACTION_DIST_INPUTS][:, 0]
            self._hidden = out[Columns.STATE_OUT]["h"]
            dist = self.module.action_dist_cls.from_logits(logits)
            actions = dist.sample()
            values = self.module.compute_values({CRITIC_OBS: critic_obs})

            self._obs, rewards, terminated, truncated, extras = self.env.step(actions)
            done = terminated | truncated
            self._returns += rewards
            self._lengths += 1
            bootstrapped = rewards.clone()
            if truncated.any():
                final_values = self.module.compute_values({CRITIC_OBS: extras["final_obs"]["critic"]})
                bootstrapped += gamma * final_values * truncated

            step = {
                Columns.OBS: obs,
                CRITIC_OBS: critic_obs,
                EPISODE_START: starts,
                Columns.ACTIONS: actions,
                Columns.ACTION_LOGP: dist.logp(actions),
                Columns.ACTION_DIST_INPUTS: logits,
                Columns.REWARDS: bootstrapped,
                Columns.VF_PREDS: values,
                "dones": done,
            }
            for name, value in step.items():
                columns.setdefault(name, []).append(value.clone())

            counted = done & self._counts
            finished.append(
                torch.stack((self._returns, self._lengths, self.env.reached_target.float()), dim=-1)[counted]
            )
            self._counts |= done
            self._returns[done] = 0.0
            self._lengths[done] = 0.0
            self._starts = done

        batch = {name: torch.stack(values, dim=1) for name, values in columns.items()}
        last_values = self.module.compute_values({CRITIC_OBS: self._obs["critic"]})
        values, dones = batch.pop(Columns.VF_PREDS), batch.pop("dones")
        rewards = batch.pop(Columns.REWARDS)
        advantages = generalized_advantages(rewards, values, last_values, dones, gamma, self.config.lambda_)
        batch[Postprocessing.VALUE_TARGETS] = advantages + values
        batch[Postprocessing.ADVANTAGES] = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batch[Columns.STATE_IN] = {"h": initial_hidden}

        self._log(horizon * self.num_envs, torch.cat(finished))
        return batch

    def _log(self, steps: int, finished: torch.Tensor) -> None:
        self.metrics.log_value(NUM_ENV_STEPS_SAMPLED, steps, reduce="sum")
        self.metrics.log_value(NUM_ENV_STEPS_SAMPLED_LIFETIME, steps, reduce="lifetime_sum", with_throughput=True)
        self.metrics.log_value(NUM_EPISODES, len(finished), reduce="sum")
        if len(finished):
            episode_return, length, success = finished.mean(dim=0).tolist()
            self.metrics.log_value(EPISODE_RETURN_MEAN, episode_return, window=10)
            self.metrics.log_value(EPISODE_LEN_MEAN, length, window=10)
            self.metrics.log_value(SUCCESS_RATE, success, window=10)

    def get_metrics(self) -> dict[str, Any]:
        return self.metrics.reduce()

    # -- state --------------------------------------------------------------------------------------

    def get_state(self, components=None, *, not_components=None, **kwargs) -> dict[str, Any]:
        state = {"weights_seq_no": self._weights_seq_no}
        if self._check_component(COMPONENT_RL_MODULE, components, not_components):
            state[COMPONENT_RL_MODULE] = self.module.get_state()
        return state

    def set_state(self, state: dict[str, Any]) -> None:
        if COMPONENT_RL_MODULE in state:
            weights = state[COMPONENT_RL_MODULE]
            # The learner wraps its modules in a MultiRLModule.
            self.module.set_state(weights.get(DEFAULT_MODULE_ID, weights))
        self._weights_seq_no = state.get("weights_seq_no", self._weights_seq_no)

    def get_ctor_args_and_kwargs(self):
        return (), {"config": self.config}

    def get_checkpointable_components(self):
        return [(COMPONENT_RL_MODULE, self.module)]

    def assert_healthy(self) -> None:
        assert self.env is not None and self.module is not None

    def stop(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None


class SequencePPOLearner(PPOTorchLearner):
    """RLlib's PPO learner, fed with minibatches of whole sequences that never leave the GPU."""

    def _create_iterator_if_necessary(
        self, *, training_data, num_epochs: int = 1, minibatch_size: int | None = None, **kwargs
    ) -> Iterator[MultiAgentBatch]:
        data = dict(training_data.batch.policy_batches[DEFAULT_MODULE_ID])
        sequences, horizon = data[Columns.OBS].shape[:2]
        per_minibatch = sequences if minibatch_size is None else max(1, minibatch_size // horizon)
        return self._minibatches(data, sequences, horizon, per_minibatch, num_epochs)

    @staticmethod
    def _minibatches(data, sequences: int, horizon: int, per_minibatch: int, epochs: int) -> Iterator[MultiAgentBatch]:
        hidden = data.pop(Columns.STATE_IN)["h"]
        for _ in range(epochs):
            order = torch.randperm(sequences, device=hidden.device)
            # Drop an incomplete last minibatch: its gradient would be noisier than the others.
            for first in range(0, sequences - per_minibatch + 1, per_minibatch):
                chosen = order[first : first + per_minibatch]
                batch = SampleBatch({name: value[chosen] for name, value in data.items()})
                batch[Columns.STATE_IN] = {"h": hidden[chosen]}
                batch.count = len(chosen) * horizon
                yield MultiAgentBatch({DEFAULT_MODULE_ID: batch}, env_steps=batch.count)


class IsaacLabPPO(PPO):
    """RLlib's PPO for environments that produce complete GPU train batches."""

    def training_step(self) -> None:
        with self.metrics.log_time((TIMERS, ENV_RUNNER_SAMPLING_TIMER)):
            data = self.env_runner.sample()
        self.metrics.aggregate([self.env_runner.get_metrics()], key=ENV_RUNNER_RESULTS)

        steps = int(np.prod(data[Columns.OBS].shape[:2]))
        lifetime = self.metrics.peek((ENV_RUNNER_RESULTS, NUM_ENV_STEPS_SAMPLED_LIFETIME), default=0)
        with self.metrics.log_time((TIMERS, LEARNER_UPDATE_TIMER)):
            results = self.learner_group.update(
                batch=MultiAgentBatch({DEFAULT_MODULE_ID: SampleBatch(data)}, env_steps=steps),
                timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: lifetime},
                num_epochs=self.config.num_epochs,
                minibatch_size=self.config.minibatch_size,
            )
            self.metrics.aggregate(results, key=LEARNER_RESULTS)

        with self.metrics.log_time((TIMERS, SYNCH_WORKER_WEIGHTS_TIMER)):
            self.env_runner_group.sync_weights(from_worker_or_learner_group=self.learner_group)


def make_ppo_config(
    env_creator,
    critic_obs_dim: int,
    num_envs: int,
    env_config: dict[str, Any] | None = None,
    horizon: int = 32,
    seed: int = 0,
    num_gpus: int = 1,
) -> PPOConfig:
    """PPO settings for the mouse. ``env_creator`` gets a dict with ``env_config``, ``num_envs`` and ``seed``."""
    batch_size = num_envs * horizon
    register_env(ENV_NAME, env_creator)
    return (
        PPOConfig(algo_class=IsaacLabPPO)
        .environment(env=ENV_NAME, env_config=env_config or {}, disable_env_checking=True)
        .env_runners(
            env_runner_cls=IsaacLabEnvRunner,
            num_env_runners=0,
            num_envs_per_env_runner=num_envs,
            rollout_fragment_length=horizon,
        )
        .learners(num_learners=0, num_gpus_per_learner=num_gpus)
        .rl_module(
            rl_module_spec=RLModuleSpec(module_class=MouseModule, model_config={"critic_obs_dim": critic_obs_dim})
        )
        .training(
            learner_class=SequencePPOLearner,
            train_batch_size_per_learner=batch_size,
            minibatch_size=batch_size // 4,
            num_epochs=4,
            lr=3e-4,
            gamma=0.99,
            lambda_=0.95,
            clip_param=0.2,
            entropy_coeff=0.003,
            vf_loss_coeff=0.5,
            vf_clip_param=float("inf"),
            grad_clip=1.0,
            grad_clip_by="global_norm",
            kl_target=0.01,
        )
        .debugging(seed=seed)
    )
