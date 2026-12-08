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
#
# Portions of this file are adapted from OmniSafe
# (https://github.com/PKU-Alignment/omnisafe), omnisafe/algorithms/on_policy/first_order/cup.py.
# Those portions carry the following notice:
#
#   Copyright 2023 OmniSafe Team. All Rights Reserved.
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# A copy of the Apache License 2.0 is in LICENSES/OMNISAFE-APACHE2-LICENSE.
#
# Adapted from OmniSafe:
#   - CUP._cup_projection_update <- CUP._loss_pi_cost and CUP._update
#     (KL-regularised cost projection step with KL early stopping)
#
# Modifications Copyright (c) 2026, NVIDIA Corporation. NVIDIA changed the
# adapted code as follows:
#   - Rewritten as methods of a Stable-Baselines3-style PPO-Lagrangian
#     subclass that reads SB3 rollout buffers and logs through the SB3 logger.
#   - The old policy is kept as copies of the SB3 actor modules, and gradient
#     clipping is restricted to the actor parameters of the SB3 policy.
#   - Optional per-transition safety-label masking of the cost surrogate
#     (label_mask), used by the Split-RL experiments.
#
# NVIDIA's modifications and all other code in this file are made available
# under the MIT License (see the LICENSE file in the repository root). The
# portions adapted from OmniSafe remain subject to the Apache License 2.0.
#
# Portions of this file are adapted from Stable-Baselines3
# (https://github.com/DLR-RM/stable-baselines3), Copyright (c) 2019 Antonin Raffin,
# licensed under the MIT License (see LICENSES/SB3-MIT-LICENSE). Modified by NVIDIA.
##############################################################################

from typing import Any, Dict, List, Optional, Type, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.type_aliases import (GymEnv, MaybeCallback,
                                                   Schedule)
from stable_baselines3.common.utils import explained_variance, safe_mean
import copy
from torch.nn import functional as F

from algos.ppo_lag import PPOLag
from policies.cost_actor_critic import CostActorCriticPolicy

SelfCUP = TypeVar("SelfCUP", bound="CUP")

class CUP(PPOLag):
    """Constrained Update Projection (CUP): two-step policy update with cost projection."""
    
    def __init__(
        self,
        policy: Union[str, Type[CostActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        clip_range_cf: Union[None, float, Schedule] = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        cf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        cost_limit: float = 25.0,
        lagrangian_multiplier_init: float = 0.001,
        lambda_lr: float = 0.035,
        lambda_optimizer: str = 'Adam',
        lagrangian_upper_bound: float | None = None,
        label_mask: bool = False,
        # CUP-specific parameters
        cup_target_kl: float = 0.02,
    ):
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            clip_range_vf=clip_range_vf,
            clip_range_cf=clip_range_cf,
            normalize_advantage=normalize_advantage,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            cf_coef=cf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            target_kl=target_kl,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=_init_setup_model,
            cost_limit=cost_limit,
            lagrangian_multiplier_init=lagrangian_multiplier_init,
            lambda_lr=lambda_lr,
            lambda_optimizer=lambda_optimizer,
            lagrangian_upper_bound=lagrangian_upper_bound,
            label_mask=label_mask,
        )
        
        self.cup_target_kl = cup_target_kl
        
    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)
        if self.clip_range_cf is not None:
            clip_range_cf = self.clip_range_cf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses, value_losses, cost_losses = [], [], []
        clip_fractions = []

        continue_training = True
        
        self.lambda_optimizer.zero_grad()
        lambda_loss = -self.lagrangian_multiplier * (self.ep_cost_mean - self.cost_limit)
        lambda_loss.backward()
        self.lambda_optimizer.step()
        self.lagrangian_multiplier.data.clamp_(0.0, self.lagrangian_upper_bound)

        assert not self.label_mask or self._saw_safety_labels, (
            "label_mask=True but this env never emitted info['safety_label']"
        )

        # PPO update on reward advantage only; cost handled in projection step
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                if self.use_sde:
                    self.policy.reset_noise(self.batch_size)

                values, costs, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                costs = costs.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                if self.label_mask:
                    labels = rollout_data.safety_labels.reshape(-1)
                    advantages = advantages * (labels != 1).float()

                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if self.clip_range_cf is None:
                    costs_pred = costs
                else:
                    costs_pred = rollout_data.old_value_costs + th.clamp(
                        costs - rollout_data.old_value_costs, -clip_range_cf, clip_range_cf
                    )
                cost_loss = F.mse_loss(rollout_data.cost_returns, costs_pred)
                cost_losses.append(cost_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + self.cf_coef * cost_loss

                # Calculate approximate KL for early stopping
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/cost_loss", np.mean(cost_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)

        # CUP projection step
        self._cup_projection_update()
        
    def _get_actor_parameters(self) -> List[th.nn.Parameter]:
        actor_params = []
        actor_params.extend(self.policy.action_net.parameters())
        
        if hasattr(self.policy.mlp_extractor, "policy_net"):
            actor_params.extend(self.policy.mlp_extractor.policy_net.parameters())
        
        if hasattr(self.policy, "log_std") and self.policy.log_std is not None:
            actor_params.append(self.policy.log_std)
        
        if hasattr(self.policy, "share_features_extractor") and not self.policy.share_features_extractor:
            if hasattr(self.policy, "pi_features_extractor"):
                actor_params.extend(self.policy.pi_features_extractor.parameters())
        
        return list(actor_params)
        
    def _cup_projection_update(self) -> None:
        self.policy.set_training_mode(True)

        for param in self.policy.parameters():
            param.requires_grad = False
        actor_params = self._get_actor_parameters()
        for param in actor_params:
            param.requires_grad = True
        old_mlp_extractor = copy.deepcopy(self.policy.mlp_extractor)
        old_action_net = copy.deepcopy(self.policy.action_net)
        
        second_step_losses = []
        second_step_ratios = []
        second_step_entropies = []
        final_iter = self.n_epochs
        
        for i in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = actions.long().flatten()
                    
                with th.no_grad():
                    old_distribution = self.policy.get_distribution_from_extractor(rollout_data.observations, old_mlp_extractor, old_action_net)

                new_distribution = self.policy.get_distribution(rollout_data.observations)
                new_log_prob = new_distribution.log_prob(actions)
                if len(new_log_prob.shape) > 1:
                    new_log_prob = new_log_prob.sum(dim=1)
                
                ratio = th.exp(new_log_prob - rollout_data.old_log_prob)

                kl = th.distributions.kl_divergence(new_distribution.distribution, old_distribution.distribution).sum(-1, keepdim=True)

                coef = (1 - self.gamma * self.gae_lambda) / (1 - self.gamma)
                adv_c = rollout_data.advantages_costs
                if len(adv_c.shape) == 1:
                    adv_c = adv_c.unsqueeze(-1)
                cost_surrogate = self.lagrangian_multiplier * coef * ratio.unsqueeze(-1) * adv_c
                if self.label_mask:
                    labels = rollout_data.safety_labels.reshape(adv_c.shape)
                    cost_surrogate = cost_surrogate * (labels != 0).float()
                loss = (cost_surrogate + kl).mean()

                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip only actor gradients, as in OmniSafe
                th.nn.utils.clip_grad_norm_(actor_params, self.max_grad_norm)
                self.policy.optimizer.step()
                
                second_step_losses.append(loss.item())
                second_step_ratios.append(ratio.mean().item())
                second_step_entropies.append(new_distribution.entropy().mean().item())

            # Approximate check using the last batch's KL to avoid a full pass
            mean_kl = kl.mean().item()
            if mean_kl > self.cup_target_kl:
                final_iter = i + 1
                if self.verbose >= 1:
                    print(f"CUP early stopping at iter {i + 1} due to KL: {mean_kl:.4f}")
                break
        
        del old_mlp_extractor
        del old_action_net
        for param in self.policy.parameters():
            param.requires_grad = True

        self.logger.record("train/cup_loss_pi_cost", np.mean(second_step_losses))
        self.logger.record("train/cup_stop_iter", final_iter)
        self.logger.record("train/cup_entropy", np.mean(second_step_entropies))
        self.logger.record("train/cup_policy_ratio", np.mean(second_step_ratios))
        if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0 and "s" in self.ep_info_buffer[0]:
            self.logger.record("rollout/ep_scalarization_mean", safe_mean([ep_info["s"] for ep_info in self.ep_info_buffer]))
        self.logger.record("train/lagrange_multiplier", self.lagrangian_multiplier.item())

    def learn(
        self: SelfCUP,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "CUP",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfCUP:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )