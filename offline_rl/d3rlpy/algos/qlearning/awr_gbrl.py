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
from typing import Optional

from ...base import DeviceArg, LearnableConfig, register_learnable
from ...constants import ActionSpace
from ...models.torch.gbrl_policies import (
    GBRLPolicy,
    GBRLTreeConfig,
    GBRLOptimizerConfig,
)
from ...types import Shape
from .base import QLearningAlgoBase
from .torch.awr_gbrl_impl import AWRGBRLImpl, AWRGBRLModules

__all__ = ["AWRGBRLConfig", "AWRGBRL"]


@dataclasses.dataclass()
class AWRGBRLConfig(LearnableConfig):
    r"""AWR with GBRL (discrete actions, shared actor-critic trees).

    Advantages are Monte-Carlo returns minus the learned value. Three modes:

    * ``guidance_mode=True``: SPLIT-RL. AWR on non-expert samples and BC on
      expert samples, kept as separate objectives during tree construction.
    * ``bc_mode=True``: AWR+BC ablation. AWR and BC losses combined into one
      gradient; ``bc_target`` (``"all"``, ``"expert"``, ``"masked"``) selects
      which samples receive each loss.
    * neither: plain AWR.

    References:
        * `Peng et al., Advantage-Weighted Regression: Simple and Scalable
          Off-Policy Reinforcement Learning.
          <https://arxiv.org/abs/1910.00177>`_
        * `Fuhrer et al., Gradient Boosting Reinforcement Learning.
          <https://arxiv.org/abs/2407.08250>`_
    """

    batch_size: int = 1024
    gamma: float = 0.99
    beta: float = 1.0
    max_weight: float = 20.0
    entropy_coef: float = 0.0
    vf_coef: float = 0.5
    normalize_advantage: bool = True
    normalize_returns: bool = True
    gradient_steps: int = 1

    # SPLIT-RL guidance mode
    guidance_mode: bool = False

    # AWR+BC ablation (single combined gradient)
    bc_mode: bool = False
    bc_coef: float = 1.0
    bc_target: str = "expert"

    tree_max_depth: int = 4
    tree_min_data_in_leaf: int = 0
    tree_n_bins: int = 256
    tree_grow_policy: str = "oblivious"
    policy_optimizer_algo: str = "SGD"
    policy_optimizer_lr: float = 1e-4
    value_optimizer_algo: str = "SGD"
    value_optimizer_lr: float = 1e-4

    policy_lr_scheduler: str = "Const"
    policy_lr_scheduler_total_iters: Optional[int] = None
    policy_stop_lr: Optional[float] = None
    value_lr_scheduler: str = "Const"
    value_lr_scheduler_total_iters: Optional[int] = None

    def __post_init__(self) -> None:
        if self.gradient_steps < 1:
            raise ValueError(
                f"gradient_steps must be >= 1 (got {self.gradient_steps})."
            )
        if self.guidance_mode and self.bc_mode:
            raise ValueError("guidance_mode and bc_mode are mutually exclusive.")
        if self.bc_target not in ("all", "expert", "masked"):
            raise ValueError(
                f"bc_target must be 'all', 'expert' or 'masked' (got {self.bc_target!r})."
            )

    def create(
        self, device: DeviceArg = False, enable_ddp: bool = False
    ) -> "AWRGBRL":
        return AWRGBRL(self, device, enable_ddp)

    @staticmethod
    def get_type() -> str:
        return "awr_gbrl"


class AWRGBRL(QLearningAlgoBase[AWRGBRLImpl, AWRGBRLConfig]):
    """AWR with GBRL."""

    def inner_create_impl(
        self, observation_shape: Shape, action_size: int
    ) -> None:
        # Flatten multi-dimensional observations
        input_dim = 1
        for dim in observation_shape:
            input_dim *= dim

        tree_config = GBRLTreeConfig(
            max_depth=self._config.tree_max_depth,
            min_data_in_leaf=self._config.tree_min_data_in_leaf,
            n_bins=self._config.tree_n_bins,
            grow_policy=self._config.tree_grow_policy,
        )
        policy_optimizer = GBRLOptimizerConfig(
            algo=self._config.policy_optimizer_algo,
            lr=self._config.policy_optimizer_lr,
            scheduler=self._config.policy_lr_scheduler,
            total_iters=self._config.policy_lr_scheduler_total_iters,
            stop_lr=self._config.policy_stop_lr,
        )
        value_optimizer = GBRLOptimizerConfig(
            algo=self._config.value_optimizer_algo,
            lr=self._config.value_optimizer_lr,
            scheduler=self._config.value_lr_scheduler,
            total_iters=self._config.value_lr_scheduler_total_iters,
        )

        policy = GBRLPolicy(
            input_dim=input_dim,
            action_size=action_size,
            tree_struct=tree_config,
            policy_optimizer=policy_optimizer,
            value_optimizer=value_optimizer,
            device=self._device,
            # SPLIT-RL: objective 0 = RL (non-expert), 1 = guidance (expert)
            n_objs=2 if self._config.guidance_mode else 1,
        )

        self._impl = AWRGBRLImpl(
            observation_shape=observation_shape,
            action_size=action_size,
            modules=AWRGBRLModules(policy=policy),
            beta=self._config.beta,
            max_weight=self._config.max_weight,
            entropy_coef=self._config.entropy_coef,
            vf_coef=self._config.vf_coef,
            normalize_advantage=self._config.normalize_advantage,
            normalize_returns=self._config.normalize_returns,
            gradient_steps=self._config.gradient_steps,
            guidance_mode=self._config.guidance_mode,
            bc_mode=self._config.bc_mode,
            bc_coef=self._config.bc_coef,
            bc_target=self._config.bc_target,
            device=self._device,
        )

    @property
    def need_returns_to_go(self) -> bool:
        return True

    def get_action_type(self) -> ActionSpace:
        return ActionSpace.DISCRETE


register_learnable(AWRGBRLConfig)
