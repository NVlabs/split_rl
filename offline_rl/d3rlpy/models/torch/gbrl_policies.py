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

"""GBRL actor-critic policy for d3rlpy (discrete actions).

A single GBRL ensemble with a shared tree structure outputs the action
logits and the state value. With ``n_objs=2`` (SPLIT-RL), each sample is
routed to the RL or the guidance objective by its label during tree
construction.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from ...types import TorchObservation
from .policies import Policy

__all__ = [
    "GBRLPolicy",
    "GBRLTreeConfig",
    "GBRLOptimizerConfig",
]


@dataclass
class GBRLTreeConfig:
    """Configuration for GBRL tree structure.

    Args:
        max_depth: Maximum depth of each tree.
        min_data_in_leaf: Minimum number of samples in a leaf.
        n_bins: Number of bins for histogram-based splitting.
        par_th: Parallelization threshold.
        grow_policy: Tree growing policy ('oblivious' or 'greedy').
    """
    max_depth: int = 4
    min_data_in_leaf: int = 1
    n_bins: int = 256
    par_th: int = 16
    grow_policy: str = "oblivious"

    def to_dict(self) -> Dict:
        return {
            "max_depth": self.max_depth,
            "min_data_in_leaf": self.min_data_in_leaf,
            "n_bins": self.n_bins,
            "par_th": self.par_th,
            "grow_policy": self.grow_policy,
        }


@dataclass
class GBRLOptimizerConfig:
    """Configuration for GBRL optimizer.

    Args:
        algo: Optimizer algorithm ('SGD', 'Adam', etc.).
        lr: Learning rate (initial LR for linear scheduler).
        scheduler: Learning rate scheduler ('Const' or 'Linear').
        total_iters: Total number of iterations for linear scheduler (T parameter).
        stop_lr: Final learning rate for Linear scheduler (decays from lr to stop_lr).
    """
    algo: str = "SGD"
    lr: float = 0.1
    scheduler: str = "Const"
    total_iters: Optional[int] = None
    stop_lr: Optional[float] = None

    def to_dict(self) -> Dict:
        result = {
            "algo": self.algo,
            "lr": self.lr,
        }
        if self.scheduler.lower() == "linear":
            result["scheduler"] = "Linear"
            if self.total_iters is None:
                raise ValueError("Linear scheduler requires total_iters (T) to be specified")
            result["T"] = self.total_iters
            if self.stop_lr is not None:
                result["stop_lr"] = self.stop_lr
        else:
            result["scheduler"] = "Const"
        return result


class GBRLPolicy(Policy):
    """GBRL actor-critic with a shared tree structure and categorical actions.

    Args:
        input_dim: Dimension of the observation space.
        action_size: Number of discrete actions.
        tree_struct: Tree structure configuration.
        policy_optimizer: Policy optimizer configuration.
        value_optimizer: Value function optimizer configuration.
        device: Device to use ('cpu' or 'cuda').
        n_objs: Number of objectives (2 for SPLIT-RL with guidance, else 1).
    """

    def __init__(
        self,
        input_dim: int,
        action_size: int,
        tree_struct: GBRLTreeConfig,
        policy_optimizer: GBRLOptimizerConfig,
        value_optimizer: GBRLOptimizerConfig,
        device: str = "cpu",
        n_objs: int = 1,
    ):
        super().__init__()
        self._logits_dim = action_size

        # Import GBRL here to avoid import errors if not installed
        from gbrl.models.actor_critic import ActorCritic

        # Policy logits occupy outputs [0, action_size); the value is the last output
        policy_opt_config = policy_optimizer.to_dict()
        policy_opt_config["start_idx"] = 0
        policy_opt_config["stop_idx"] = self._logits_dim
        value_opt_config = value_optimizer.to_dict()
        value_opt_config["start_idx"] = self._logits_dim
        value_opt_config["stop_idx"] = self._logits_dim + 1

        # GBRL expects device as string 'cpu' or 'cuda' (no device index)
        gbrl_device = 'cuda' if device is not None and 'cuda' in str(device) else 'cpu'

        self._model = ActorCritic(
            tree_struct=tree_struct.to_dict(),
            input_dim=input_dim,
            output_dim=self._logits_dim + 1,
            shared_tree_struct=True,
            policy_optimizer=policy_opt_config,
            value_optimizer=value_opt_config,
            params={'n_objs': n_objs},
            device=gbrl_device,
        )

        self._last_observations: Optional[np.ndarray] = None

    def get_device(self) -> torch.device:
        """Get the device GBRL model outputs tensors on."""
        if self._model.get_device() == 'cuda':
            return torch.device('cuda')
        return torch.device('cpu')

    def _to_numpy(self, x: TorchObservation) -> np.ndarray:
        """Convert observation to numpy array."""
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy() if x.is_cuda else x.detach().numpy()
        return x

    def __call__(self, x: TorchObservation, requires_grad: bool = True) -> torch.Tensor:
        return self.forward(x, requires_grad)

    def forward(self, x: TorchObservation, requires_grad: bool = True) -> torch.Tensor:
        """Returns the action logits."""
        obs = self._to_numpy(x)
        self._last_observations = obs
        return self._model.predict_policy(obs, requires_grad=requires_grad, tensor=True)

    def predict_values(self, x: TorchObservation, requires_grad: bool = True) -> torch.Tensor:
        """Predict state values."""
        obs = self._to_numpy(x)
        self._last_observations = obs
        return self._model.predict_values(obs, requires_grad=requires_grad, tensor=True)

    def forward_combined(
        self, x: TorchObservation, requires_grad: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (logits, values) from one forward pass.

        Required for GBRL's step() which needs both params from the same
        forward pass.
        """
        obs = self._to_numpy(x)
        self._last_observations = obs
        return self._model(obs, requires_grad=requires_grad, tensor=True)

    def step(
        self,
        policy_grads: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]] = None,
        value_grads: Optional[torch.Tensor] = None,
        obj_labels: Optional[torch.Tensor] = None,
    ) -> None:
        """Perform one GBRL boosting step (add a tree) on the last observations.

        Args:
            policy_grads: None to use the backprop gradients of the last
                forward pass, or for SPLIT-RL a tuple (rl_grads, guidance_grads).
            value_grads: Value gradients (SPLIT-RL only).
            obj_labels: Objective label per sample (SPLIT-RL only):
                0 = RL, 1 = guidance.
        """
        # policy_grads stay torch tensors; ActorCritic.step() handles the tuple.
        if obj_labels is not None:
            obj_labels = obj_labels.detach().cpu().numpy()

        self._model.step(
            observations=self._last_observations,
            policy_grads=policy_grads,
            value_grads=value_grads,
            obj_labels=obj_labels,
        )

    def get_iteration(self) -> Union[int, tuple]:
        """Get current boosting iteration."""
        return self._model.get_iteration()

    def get_num_trees(self) -> Union[int, tuple]:
        """Get current number of trees."""
        return self._model.get_num_trees()

    def get_params(self):
        """Get model parameters (tree leaf values)."""
        return self._model.get_params()

    def get_grads(self):
        """Get gradients."""
        return self._model.get_grads()

    def extract_grads(self):
        """Extract gradients from last backward pass."""
        return self._model.extract_grads()
