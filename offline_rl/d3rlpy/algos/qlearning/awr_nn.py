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

"""AWR with Neural Network."""
import dataclasses

from ...base import DeviceArg, LearnableConfig, register_learnable
from ...constants import ActionSpace
from ...models.builders import create_categorical_policy, create_value_function
from ...models.encoders import EncoderFactory, make_encoder_field
from ...optimizers.optimizers import OptimizerFactory, make_optimizer_field
from ...types import Shape
from .base import QLearningAlgoBase
from .torch.awr_nn_impl import AWRNNImpl, AWRNNModules

__all__ = ["AWRNNConfig", "AWRNN"]


@dataclasses.dataclass()
class AWRNNConfig(LearnableConfig):
    r"""AWR with Neural Network.

    References:
        * `Peng et al., Advantage-Weighted Regression: Simple and Scalable
          Off-Policy Reinforcement Learning.
          <https://arxiv.org/abs/1910.00177>`_
    """

    batch_size: int = 256
    policy_learning_rate: float = 1e-4
    value_learning_rate: float = 1e-4
    gamma: float = 0.99
    beta: float = 0.5
    max_weight: float = 20.0
    entropy_coef: float = 0.01
    bc_coef: float = 0.0
    # Which samples get each loss when bc_coef > 0: "all" (AWR + BC on all),
    # "expert" (AWR on all, BC on expert), "masked" (AWR on non-expert, BC on expert)
    bc_target: str = "expert"
    max_grad_norm: float = 10.0
    normalize_advantage: bool = True
    normalize_returns: bool = True
    value_gradient_steps: int = 1
    policy_gradient_steps: int = 1
    optim_factory: OptimizerFactory = make_optimizer_field()
    encoder_factory: EncoderFactory = make_encoder_field()

    def create(
        self, device: DeviceArg = False, enable_ddp: bool = False
    ) -> "AWRNN":
        return AWRNN(self, device, enable_ddp)

    @staticmethod
    def get_type() -> str:
        return "awr_nn"


class AWRNN(QLearningAlgoBase[AWRNNImpl, AWRNNConfig]):
    def inner_create_impl(
        self, observation_shape: Shape, action_size: int
    ) -> None:
        policy = create_categorical_policy(
            observation_shape,
            action_size,
            self._config.encoder_factory,
            device=self._device,
            enable_ddp=self._enable_ddp,
        )
        value_func = create_value_function(
            observation_shape,
            self._config.encoder_factory,
            device=self._device,
            enable_ddp=self._enable_ddp,
        )

        policy_optim = self._config.optim_factory.create(
            policy.named_modules(),
            lr=self._config.policy_learning_rate,
            compiled=self.compiled,
        )
        value_optim = self._config.optim_factory.create(
            value_func.named_modules(),
            lr=self._config.value_learning_rate,
            compiled=self.compiled,
        )

        modules = AWRNNModules(
            policy=policy,
            value_func=value_func,
            policy_optim=policy_optim,
            value_optim=value_optim,
        )

        self._impl = AWRNNImpl(
            observation_shape=observation_shape,
            action_size=action_size,
            modules=modules,
            beta=self._config.beta,
            max_weight=self._config.max_weight,
            entropy_coef=self._config.entropy_coef,
            bc_coef=self._config.bc_coef,
            bc_target=self._config.bc_target,
            max_grad_norm=self._config.max_grad_norm,
            normalize_advantage=self._config.normalize_advantage,
            normalize_returns=self._config.normalize_returns,
            value_gradient_steps=self._config.value_gradient_steps,
            policy_gradient_steps=self._config.policy_gradient_steps,
            device=self._device,
        )

    @property
    def need_returns_to_go(self) -> bool:
        return True

    def get_action_type(self) -> ActionSpace:
        return ActionSpace.DISCRETE


register_learnable(AWRNNConfig)
