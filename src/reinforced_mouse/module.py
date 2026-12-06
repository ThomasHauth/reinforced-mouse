"""The neural network that drives the mouse, as an RLlib ``RLModule``.

Actor (this is what would run on the mouse)::

    3 touch bits + 2 last wheel commands -> linear -> GRU -> linear -> 2 wheel speeds

The GRU is essential. Touch sensors say nothing about a wall until the mouse hits it, so one reading
is never enough to decide: the network has to remember what it bumped into and how it has moved since.

Critic (training only): an MLP on privileged simulator state. A critic that knows the labyrinth gives
much cleaner learning signals, and because the actor never sees its input, the trained mouse still
depends on nothing but touch.
"""

from __future__ import annotations

from typing import Any

import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.distribution.torch.torch_distribution import TorchDiagGaussian
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from torch import nn

#: Batch column with the privileged critic input, shape (B, T, critic_obs_dim).
CRITIC_OBS = "critic_obs"
#: Batch column that is True where a new episode starts, shape (B, T). The memory is wiped there.
EPISODE_START = "episode_start"


class MouseModule(TorchRLModule, ValueFunctionAPI):
    """Recurrent touch-only actor with a privileged critic.

    ``model_config`` keys: ``critic_obs_dim`` (required), ``hidden_size``, ``critic_hidden_sizes``,
    ``initial_log_std``.
    """

    def setup(self) -> None:
        config = self.model_config
        obs_dim = self.observation_space.shape[0]
        action_dim = self.action_space.shape[0]
        self.hidden_size = config.get("hidden_size", 128)

        self.encoder = nn.Sequential(nn.Linear(obs_dim, 64), nn.ELU())
        self.memory = nn.GRUCell(64, self.hidden_size)
        self.policy_head = nn.Sequential(nn.Linear(self.hidden_size, 64), nn.ELU(), nn.Linear(64, action_dim))
        self.log_std = nn.Parameter(torch.full((action_dim,), float(config.get("initial_log_std", -0.5))))
        # Start with near-zero mean actions, so that early behaviour is driven by exploration noise.
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)

        layers, size = [], config["critic_obs_dim"]
        for width in config.get("critic_hidden_sizes", (256, 128)):
            layers += [nn.Linear(size, width), nn.ELU()]
            size = width
        self.critic = nn.Sequential(*layers, nn.Linear(size, 1))

        self.action_dist_cls = TorchDiagGaussian

    def get_initial_state(self) -> dict[str, torch.Tensor]:
        return {"h": torch.zeros(self.hidden_size)}

    def _forward(self, batch: dict[str, Any], **kwargs) -> dict[str, Any]:
        """Run the actor over a batch of sequences, shape (B, T, obs_dim)."""
        features = self.encoder(batch[Columns.OBS])
        hidden = batch[Columns.STATE_IN]["h"]
        starts = batch.get(EPISODE_START)
        outputs = []
        for t in range(features.shape[1]):
            if starts is not None:
                hidden = hidden * (~starts[:, t]).unsqueeze(-1)
            hidden = self.memory(features[:, t], hidden)
            outputs.append(hidden)
        mean = self.policy_head(torch.stack(outputs, dim=1))
        return {
            Columns.ACTION_DIST_INPUTS: torch.cat((mean, self.log_std.expand_as(mean)), dim=-1),
            Columns.STATE_OUT: {"h": hidden},
        }

    def compute_values(self, batch: dict[str, Any], embeddings: Any | None = None) -> torch.Tensor:
        return self.critic(batch[CRITIC_OBS]).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One deterministic control step: (N, obs_dim), (N, hidden) -> wheel speeds (N, 2), new hidden."""
        out = self._forward({Columns.OBS: obs.unsqueeze(1), Columns.STATE_IN: {"h": hidden}})
        mean = out[Columns.ACTION_DIST_INPUTS][:, 0].chunk(2, dim=-1)[0]
        return mean.clamp(-1.0, 1.0), out[Columns.STATE_OUT]["h"]
