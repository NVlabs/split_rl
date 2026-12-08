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

import dataclasses
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from ....models.torch.gbrl_policies import GBRLPolicy
from ....torch_utility import Modules, TorchMiniBatch
from ....types import Shape, TorchObservation
from ..base import QLearningAlgoImplBase

__all__ = ["AWRGBRLImpl", "AWRGBRLModules"]


@dataclasses.dataclass(frozen=True)
class AWRGBRLModules(Modules):
    policy: GBRLPolicy

    def create_checkpointer(self, device: str):
        from ....torch_utility import Checkpointer
        return Checkpointer(modules={}, device=device)


class AWRGBRLImpl(QLearningAlgoImplBase):

    _modules: AWRGBRLModules
    _beta: float
    _max_weight: float
    _entropy_coef: float
    _vf_coef: float
    _normalize_advantage: bool
    _normalize_returns: bool
    _gradient_steps: int
    _guidance_mode: bool
    _bc_mode: bool
    _bc_coef: float
    _bc_target: str

    def __init__(
        self,
        observation_shape: Shape,
        action_size: int,
        modules: AWRGBRLModules,
        beta: float,
        max_weight: float,
        entropy_coef: float,
        vf_coef: float,
        normalize_advantage: bool,
        normalize_returns: bool,
        gradient_steps: int,
        guidance_mode: bool,
        bc_mode: bool,
        bc_coef: float,
        bc_target: str,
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
        self._vf_coef = vf_coef
        self._normalize_advantage = normalize_advantage
        self._normalize_returns = normalize_returns
        self._gradient_steps = gradient_steps
        self._guidance_mode = guidance_mode
        self._bc_mode = bc_mode
        self._bc_coef = bc_coef
        self._bc_target = bc_target
        self._returns_mean: float = 0.0
        self._returns_std: float = 1.0

    def inner_predict_best_action(self, x: TorchObservation) -> torch.Tensor:
        return self._modules.policy(x, requires_grad=False).argmax(dim=-1)

    def inner_sample_action(self, x: TorchObservation) -> torch.Tensor:
        logits = self._modules.policy(x, requires_grad=False)
        return Categorical(logits=logits).sample()

    def inner_predict_value(
        self, x: TorchObservation, action: torch.Tensor
    ) -> torch.Tensor:
        return self._modules.policy.predict_values(x, requires_grad=False)

    def compute_mc_advantage_from_returns(
        self,
        observations: np.ndarray,
        mc_returns: np.ndarray,
    ) -> np.ndarray:
        """Compute A = Q_mc - V from precomputed MC returns."""
        with torch.no_grad():
            values = self._modules.policy.predict_values(
                observations, requires_grad=False
            )
        return mc_returns - values.cpu().numpy().squeeze()

    def set_return_stats(self, mean: float, std: float) -> None:
        self._returns_mean = mean
        self._returns_std = std

    def _normalize_mc_returns(self, mc_returns: np.ndarray) -> np.ndarray:
        return ((mc_returns - self._returns_mean) / self._returns_std).astype(np.float32)

    @staticmethod
    def _flat_actions(actions: torch.Tensor) -> torch.Tensor:
        return actions.squeeze(-1).long()

    def _compute_policy_loss(
        self,
        logits: torch.Tensor,
        actions: torch.Tensor,
        weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(self._flat_actions(actions))
        entropy_loss = -dist.entropy().mean()
        policy_loss = -(log_prob * weights).mean()
        return policy_loss, entropy_loss

    def _compute_policy_loss_masked(
        self,
        logits: torch.Tensor,
        actions: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """AWR policy loss restricted to samples where mask=True.

        Entropy is also taken over masked samples only, so unmasked samples
        get zero gradient in this channel (each sample belongs to one objective).
        """
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(self._flat_actions(actions))
        entropy = dist.entropy()

        n_masked = mask.sum().clamp(min=1)
        entropy_loss = -entropy[mask].sum() / n_masked

        masked_weights = weights * mask.float()
        policy_loss = -(log_prob * masked_weights).sum() / n_masked

        return policy_loss, entropy_loss

    def _compute_awr_weights(self, advantages_t: torch.Tensor) -> torch.Tensor:
        if self._normalize_advantage and len(advantages_t) > 1:
            adv = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
        else:
            adv = advantages_t
        scaled = torch.clamp(adv / self._beta, min=-50.0, max=50.0)
        return torch.clamp(torch.exp(scaled), max=self._max_weight)

    @staticmethod
    def _expert_mask(batch: TorchMiniBatch, gbrl_device: torch.device) -> torch.Tensor:
        """Per-sample guidance label: True for expert transitions."""
        return batch.expert_labels.squeeze(-1).to(gbrl_device).round() == 1

    def _splitrl_step(
        self,
        batch: TorchMiniBatch,
        policy_output: torch.Tensor,
        values: torch.Tensor,
        actions: torch.Tensor,
        weights: torch.Tensor,
        returns_t: torch.Tensor,
        gbrl_device: torch.device,
    ) -> Dict:
        """SPLIT-RL: two passes with structurally separated gradients.

        Objective 0 (RL) is AWR on non-expert samples; objective 1 (guidance)
        is BC on expert samples.
        """
        expert_mask = self._expert_mask(batch, gbrl_device)
        non_expert_mask = ~expert_mask
        objective_labels = expert_mask.long()
        n_non_expert = int(non_expert_mask.sum().item())
        n_expert = int(expert_mask.sum().item())
        n_samples = len(actions)

        # --- PASS 1: AWR on non-expert ---
        policy_loss, entropy_loss = self._compute_policy_loss_masked(
            policy_output, actions, weights, non_expert_mask)

        value_loss = 0.5 * F.mse_loss(values.squeeze(), returns_t)
        rl_loss = policy_loss + self._entropy_coef * entropy_loss + self._vf_coef * value_loss
        rl_loss.backward()

        rl_policy_grad, rl_value_grad = self._modules.policy.extract_grads()
        rl_policy_grad = rl_policy_grad * n_non_expert
        rl_value_grad = rl_value_grad * n_samples

        # --- PASS 2: Guidance (BC) on expert ---
        guidance_loss, guidance_policy_grad = self._compute_guidance_pass(
            batch, actions, expert_mask, rl_policy_grad, gbrl_device)

        rl_policy_grad, guidance_policy_grad = self._normalize_grad_channels(
            rl_policy_grad, guidance_policy_grad, non_expert_mask, expert_mask)

        value_grads = rl_value_grad
        if value_grads.ndim == 1:
            value_grads = value_grads[:, None]

        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'policy_grads': (rl_policy_grad, guidance_policy_grad),
            'value_grads': value_grads,
            'obj_labels': objective_labels,
            'kl_loss': guidance_loss.item(),
            'n_expert': n_expert,
            'n_non_expert': n_non_expert,
        }

    def _compute_guidance_pass(
        self,
        batch: TorchMiniBatch,
        actions: torch.Tensor,
        expert_mask: torch.Tensor,
        rl_policy_grad: torch.Tensor,
        gbrl_device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Guidance gradient on expert samples (second forward pass)."""
        policy_output_2, _ = self._modules.policy.forward_combined(
            batch.observations, requires_grad=True)

        n_expert = int(expert_mask.sum().item())

        if not expert_mask.any():
            return torch.tensor(0.0, device=gbrl_device), torch.zeros_like(rl_policy_grad)

        actions_flat = actions.squeeze(-1).long()
        loss = F.cross_entropy(policy_output_2[expert_mask], actions_flat[expert_mask])

        loss.backward()
        guidance_grad, _ = self._modules.policy.extract_grads()
        return loss, guidance_grad * n_expert

    def _normalize_grad_channels(
        self,
        rl_grad: torch.Tensor,
        guidance_grad: torch.Tensor,
        non_expert_mask: torch.Tensor,
        expert_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rescale the RL and guidance gradient channels to unit std (mask-aware).

        Puts both channels on the same scale so neither objective dominates
        the shared tree splits.
        """
        rl_std = (rl_grad[non_expert_mask].std() + 1e-8
                  if non_expert_mask.any() else rl_grad.std() + 1e-8)
        kl_std = (guidance_grad[expert_mask].std() + 1e-8
                  if expert_mask.any() else guidance_grad.std() + 1e-8)
        return rl_grad / rl_std, guidance_grad / kl_std

    def _awr_bc_step(
        self,
        batch: TorchMiniBatch,
        policy_output: torch.Tensor,
        values: torch.Tensor,
        actions: torch.Tensor,
        weights: torch.Tensor,
        returns_t: torch.Tensor,
        gbrl_device: torch.device,
    ) -> Dict:
        """AWR+BC: single combined gradient, no structural separation.

        ``bc_target`` selects which samples receive each loss:

        * ``"all"``: AWR and BC on all samples.
        * ``"expert"``: AWR on all samples, BC on expert samples only.
        * ``"masked"``: AWR on non-expert samples only, BC on expert samples only.
        """
        expert_mask = self._expert_mask(batch, gbrl_device)
        non_expert_mask = ~expert_mask
        n_expert = int(expert_mask.sum().item())
        n_non_expert = int(non_expert_mask.sum().item())

        if self._bc_target == "masked":
            policy_loss, entropy_loss = self._compute_policy_loss_masked(
                policy_output, actions, weights, non_expert_mask)
        else:
            policy_loss, entropy_loss = self._compute_policy_loss(
                policy_output, actions, weights)

        bc_mask = (torch.ones_like(expert_mask) if self._bc_target == "all"
                   else expert_mask)
        if bc_mask.any():
            bc_loss = F.cross_entropy(
                policy_output[bc_mask], self._flat_actions(actions)[bc_mask])
        else:
            bc_loss = torch.tensor(0.0, device=gbrl_device)

        value_loss = 0.5 * F.mse_loss(values.squeeze(), returns_t)
        loss = (policy_loss + self._bc_coef * bc_loss
                + self._entropy_coef * entropy_loss + self._vf_coef * value_loss)
        loss.backward()

        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'kl_loss': bc_loss.item(),
            'n_expert': n_expert,
            'n_non_expert': n_non_expert,
        }

    def _awr_step(
        self,
        policy_output: torch.Tensor,
        values: torch.Tensor,
        actions: torch.Tensor,
        weights: torch.Tensor,
        returns_t: torch.Tensor,
    ) -> Dict:
        """Plain AWR step."""
        policy_loss, entropy_loss = self._compute_policy_loss(
            policy_output, actions, weights)

        value_loss = 0.5 * F.mse_loss(values.squeeze(), returns_t)
        loss = policy_loss + self._entropy_coef * entropy_loss + self._vf_coef * value_loss
        loss.backward()

        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
        }

    def _collect_tree_stats(
        self, values, theta_maxs, theta_mins, theta_grad_maxs, theta_grad_mins,
        value_maxs, value_mins, value_grad_maxs, value_grad_mins,
    ) -> None:
        theta, _ = self._modules.policy.get_params()
        theta_grad, value_grad = self._modules.policy.get_grads()

        theta_maxs.append(float(theta.max()))
        theta_mins.append(float(theta.min()))
        value_maxs.append(float(values.max().item()))
        value_mins.append(float(values.min().item()))
        theta_grad_maxs.append(float(theta_grad.max()))
        theta_grad_mins.append(float(theta_grad.min()))
        value_grad_maxs.append(float(value_grad.max()))
        value_grad_mins.append(float(value_grad.min()))

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def inner_update(
        self, batch: TorchMiniBatch, grad_step: int
    ) -> Dict[str, float]:
        gbrl_device = self._modules.policy.get_device()

        obs_np = batch.observations.cpu().numpy()
        actions = batch.actions.to(gbrl_device)

        mc_returns = batch.returns_to_go.cpu().numpy().squeeze()
        if self._normalize_returns:
            mc_returns = self._normalize_mc_returns(mc_returns)
        advantages = self.compute_mc_advantage_from_returns(obs_np, mc_returns)

        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=gbrl_device)
        returns_t = torch.tensor(mc_returns, dtype=torch.float32, device=gbrl_device)

        policy_losses, value_losses, entropy_losses = [], [], []
        weights_maxs, weights_mins = [], []
        theta_maxs, theta_mins = [], []
        theta_grad_maxs, theta_grad_mins = [], []
        value_maxs, value_mins = [], []
        value_grad_maxs, value_grad_mins = [], []

        result = {}
        for _ in range(self._gradient_steps):
            weights = self._compute_awr_weights(advantages_t)
            policy_output, values = self._modules.policy.forward_combined(
                batch.observations, requires_grad=True)

            if self._guidance_mode:
                result = self._splitrl_step(
                    batch, policy_output, values, actions, weights,
                    returns_t, gbrl_device)
            elif self._bc_mode:
                result = self._awr_bc_step(
                    batch, policy_output, values, actions, weights,
                    returns_t, gbrl_device)
            else:
                result = self._awr_step(
                    policy_output, values, actions, weights, returns_t)

            if not self._guidance_mode:
                self._modules.policy.extract_grads()

            self._modules.policy.step(
                policy_grads=result.get('policy_grads'),
                value_grads=result.get('value_grads'),
                obj_labels=result.get('obj_labels'),
            )

            self._collect_tree_stats(
                values, theta_maxs, theta_mins, theta_grad_maxs, theta_grad_mins,
                value_maxs, value_mins, value_grad_maxs, value_grad_mins)

            policy_losses.append(result['policy_loss'])
            value_losses.append(result['value_loss'])
            entropy_losses.append(result['entropy_loss'])
            weights_maxs.append(weights.max().item())
            weights_mins.append(weights.min().item())

        metrics = {
            "policy_loss": np.mean(policy_losses),
            "value_loss": np.mean(value_losses),
            "entropy_loss": np.mean(entropy_losses),
            "weights_max": np.mean(weights_maxs),
            "weights_min": np.mean(weights_mins),
        }

        if self._guidance_mode or self._bc_mode:
            metrics["kl_loss"] = result.get('kl_loss', 0.0)
            metrics["n_expert_samples"] = result.get('n_expert', 0)
            metrics["n_non_expert_samples"] = result.get('n_non_expert', 0)

        metrics["theta_max"] = np.mean(theta_maxs)
        metrics["theta_min"] = np.mean(theta_mins)
        metrics["theta_grad_max"] = np.mean(theta_grad_maxs)
        metrics["theta_grad_min"] = np.mean(theta_grad_mins)
        metrics["value_max"] = np.mean(value_maxs)
        metrics["value_min"] = np.mean(value_mins)
        metrics["value_grad_max"] = np.mean(value_grad_maxs)
        metrics["value_grad_min"] = np.mean(value_grad_mins)
        metrics["policy_boosting_iterations"] = float(self._modules.policy.get_iteration())
        metrics["policy_num_trees"] = float(self._modules.policy.get_num_trees())

        return metrics
