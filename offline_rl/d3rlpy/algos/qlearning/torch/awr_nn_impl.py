##############################################################################
# Copyright (c) 2024-2026, NVIDIA Corporation. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
##############################################################################

"""AWR neural network implementation."""
import dataclasses
from typing import Dict

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from ....models.torch import CategoricalPolicy, ValueFunction
from ....optimizers import OptimizerWrapper
from ....torch_utility import Modules, TorchMiniBatch
from ....types import Shape, TorchObservation
from ..base import QLearningAlgoImplBase

__all__ = ["AWRNNImpl", "AWRNNModules"]


@dataclasses.dataclass(frozen=True)
class AWRNNModules(Modules):
    policy: CategoricalPolicy
    value_func: ValueFunction
    policy_optim: OptimizerWrapper
    value_optim: OptimizerWrapper


class AWRNNImpl(QLearningAlgoImplBase):
    """AWR with separate policy and value networks."""

    _modules: AWRNNModules
    _beta: float
    _max_weight: float
    _entropy_coef: float
    _bc_coef: float
    _bc_target: str
    _max_grad_norm: float
    _normalize_advantage: bool
    _normalize_returns: bool
    _returns_mean: float
    _returns_std: float
    _value_gradient_steps: int
    _policy_gradient_steps: int

    def __init__(
        self,
        observation_shape: Shape,
        action_size: int,
        modules: AWRNNModules,
        beta: float,
        max_weight: float,
        entropy_coef: float,
        bc_coef: float,
        bc_target: str,
        max_grad_norm: float,
        normalize_advantage: bool,
        normalize_returns: bool,
        value_gradient_steps: int,
        policy_gradient_steps: int,
        device: str,
    ):
        super().__init__(
            observation_shape=observation_shape,
            action_size=action_size,
            modules=modules,
            device=device,
        )
        self._beta = beta
        self._max_weight = max_weight
        self._entropy_coef = entropy_coef
        self._bc_coef = bc_coef
        self._bc_target = bc_target
        self._max_grad_norm = max_grad_norm
        self._normalize_advantage = normalize_advantage
        self._normalize_returns = normalize_returns
        self._value_gradient_steps = value_gradient_steps
        self._policy_gradient_steps = policy_gradient_steps
        self._returns_mean = 0.0
        self._returns_std = 1.0

    def set_return_stats(self, mean: float, std: float) -> None:
        self._returns_mean = mean
        self._returns_std = std

    def inner_predict_best_action(self, x: TorchObservation) -> torch.Tensor:
        return self._modules.policy(x).logits.argmax(dim=-1)

    def inner_sample_action(self, x: TorchObservation) -> torch.Tensor:
        dist = Categorical(logits=self._modules.policy(x).logits)
        return dist.sample()

    def inner_predict_value(
        self, x: TorchObservation, action: torch.Tensor
    ) -> torch.Tensor:
        return self._modules.value_func(x)

    def inner_update(
        self, batch: TorchMiniBatch, grad_step: int
    ) -> Dict[str, float]:
        obs = batch.observations
        actions = batch.actions.squeeze(-1).long()

        # MC returns from precomputed returns_to_go
        returns = batch.returns_to_go.squeeze(-1)
        if self._normalize_returns and self._returns_std > 1e-8:
            returns = (returns - self._returns_mean) / self._returns_std

        with torch.no_grad():
            values_frozen = self._modules.value_func(obs).squeeze(-1)
            advantages = returns - values_frozen
            if self._normalize_advantage:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # AWR weights
        scaled = torch.clamp(advantages / self._beta, min=-50.0, max=50.0)
        weights = torch.clamp(torch.exp(scaled), max=self._max_weight).detach()

        # Value updates
        value_loss_val = 0.0
        for _ in range(self._value_gradient_steps):
            values = self._modules.value_func(obs).squeeze(-1)
            value_loss = 0.5 * F.mse_loss(values, returns)

            self._modules.value_optim.zero_grad()
            value_loss.backward()
            if self._max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self._modules.value_func.parameters(),
                    self._max_grad_norm,
                )
            self._modules.value_optim.step()
            value_loss_val = value_loss.item()

        # Policy updates
        awr_loss_val = 0.0
        entropy_val = 0.0
        bc_loss_val = 0.0
        n_expert = 0
        for _ in range(self._policy_gradient_steps):
            logits = self._modules.policy(obs).logits
            log_probs = F.log_softmax(logits, dim=-1)
            action_log_probs = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)

            expert_mask = batch.expert_labels.squeeze(-1).round() == 1
            non_expert_mask = ~expert_mask
            n_expert = int(expert_mask.sum().item())

            # AWR policy loss ("masked": non-expert samples only)
            if self._bc_target == "masked" and self._bc_coef > 0:
                n_non_expert = non_expert_mask.sum().clamp(min=1)
                awr_loss = -(action_log_probs * weights * non_expert_mask.float()).sum() / n_non_expert
            else:
                awr_loss = -(action_log_probs * weights).mean()

            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * log_probs).sum(-1).mean()

            # BC loss ("all": every sample; "expert"/"masked": expert samples)
            bc_loss = torch.tensor(0.0, device=self._device)
            if self._bc_coef > 0:
                bc_mask = (torch.ones_like(expert_mask) if self._bc_target == "all"
                           else expert_mask)
                if bc_mask.any():
                    bc_loss = F.cross_entropy(logits[bc_mask], actions[bc_mask])

            policy_loss = (awr_loss
                           + self._bc_coef * bc_loss
                           - self._entropy_coef * entropy)

            self._modules.policy_optim.zero_grad()
            policy_loss.backward()
            if self._max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self._modules.policy.parameters(),
                    self._max_grad_norm,
                )
            self._modules.policy_optim.step()

            awr_loss_val = awr_loss.item()
            entropy_val = entropy.item()
            bc_loss_val = bc_loss.item()

        metrics: Dict[str, float] = {
            "policy_loss": awr_loss_val,
            "value_loss": value_loss_val,
            "entropy_loss": -entropy_val,
            "weights_max": weights.max().item(),
            "weights_min": weights.min().item(),
        }
        if self._bc_coef > 0:
            metrics["kl_loss"] = bc_loss_val
            metrics["n_expert_samples"] = float(n_expert)
            metrics["n_non_expert_samples"] = float(len(actions) - n_expert)
        return metrics
