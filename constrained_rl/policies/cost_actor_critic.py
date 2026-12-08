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
# Portions of this file are adapted from Stable-Baselines3
# (https://github.com/DLR-RM/stable-baselines3), Copyright (c) 2019 Antonin Raffin,
# licensed under the MIT License (see LICENSES/SB3-MIT-LICENSE). Modified by NVIDIA.
#
# Portions of this file are adapted from SB3-Contrib
# (https://github.com/Stable-Baselines-Team/stable-baselines3-contrib),
# Copyright (c) 2020 Stable-Baselines Team, licensed under the MIT License
# (see LICENSES/SB3-CONTRIB-MIT-LICENSE). Modified by NVIDIA.
##############################################################################

from typing import Any, Dict, List, Optional, Tuple, Type, Union

import gymnasium as gym
import numpy as np
import torch as th
import collections
from gbrl.models.actor_critic import CostActorCritic
from functools import partial

import warnings
from gymnasium import spaces
from stable_baselines3.common.distributions import (
    BernoulliDistribution, CategoricalDistribution, DiagGaussianDistribution,
    Distribution, MultiCategoricalDistribution,
    StateDependentNoiseDistribution, make_proba_distribution)
from stable_baselines3.common.policies import BasePolicy, ActorCriticPolicy
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import (BaseFeaturesExtractor,
                                                   FlattenExtractor,
                                                   NatureCNN)
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.utils import is_vectorized_observation
from torch import nn
from stable_baselines3.common.utils import get_device


class CostActorCriticPolicyGBRL(BasePolicy):
    """
    GBRL actor-critic policy with policy, value and cost outputs.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param tree_struct: GBRL tree structure parameters
    :param tree_optimizer: GBRL optimizer parameters (policy/value/cost optimizers and shared params)
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param shared_tree_struct: Whether policy, value and cost outputs share one tree ensemble
    :param log_std_schedule: Learning rate schedule for the log standard deviation
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param is_categorical: Whether observations are categorical (passed to GBRL as raw arrays)
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Schedule,
        tree_struct: Dict = None,
        tree_optimizer: Dict = None,
        use_sde: bool = False,
        log_std_init: float = -2.0,
        shared_tree_struct: bool = True,
        log_std_schedule: Schedule = None,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        is_categorical: bool = False
    ):

        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
        )

        self.is_categorical = is_categorical
        self.shared_tree_struct = shared_tree_struct

        self.logits_dim = get_action_dim(action_space)
        if isinstance(action_space, gym.spaces.Discrete):
            self.logits_dim = self.logits_dim*action_space.n
        elif isinstance(action_space, gym.spaces.MultiDiscrete):
            self.logits_dim = action_space.nvec.sum()

        self.features_extractor = features_extractor_class(self.observation_space, **self.features_extractor_kwargs)
        self.features_dim = self.features_extractor.features_dim
        self.log_std_schedule = log_std_schedule

        self.log_std_init = log_std_init
        self.log_std_optimizer = None
        self.policy_device = tree_optimizer.get('device', 'cpu')

        # Action distribution
        self.action_dist = make_proba_distribution(action_space)
        self._build(tree_struct, tree_optimizer, log_std_schedule)

    def _build(self, tree_struct: Dict, tree_optimizer: Dict, log_std_schedule: Schedule) -> None:

        policy_optimizer = tree_optimizer['policy_optimizer']
        policy_optimizer['start_idx'] = 0
        policy_optimizer['stop_idx'] = self.logits_dim
        value_optimizer = tree_optimizer.get('value_optimizer', None)
        if value_optimizer is not None:
            value_start_idx = self.logits_dim if self.shared_tree_struct else 0
            value_optimizer['start_idx'] = value_start_idx
            value_optimizer['stop_idx'] = value_start_idx + 1
        else:
            policy_optimizer['stop_idx'] = self.logits_dim + 1

        cost_optimizer = tree_optimizer.get('cost_optimizer', None)
        if cost_optimizer is not None:
            cost_start_idx = self.logits_dim + 1 if self.shared_tree_struct else 0
            cost_optimizer['start_idx'] = cost_start_idx
            cost_optimizer['stop_idx'] = cost_start_idx + 1
        else:
            policy_optimizer['stop_idx'] = self.logits_dim + 2

        if isinstance(self.action_dist, DiagGaussianDistribution):
            self.log_std = nn.Parameter(th.ones(self.action_dist.action_dim) * self.log_std_init, requires_grad=True)
            assert log_std_schedule is not None, "log_std_schedule is None"
            self.log_std_optimizer = th.optim.Adam([self.log_std], lr=log_std_schedule(1))

        self.model = CostActorCritic(tree_struct=tree_struct,
                                     input_dim=self.features_dim,
                                     output_dim=self.logits_dim + 2,
                                     shared_tree_struct=self.shared_tree_struct,
                                     policy_optimizer=policy_optimizer,
                                     value_optimizer=value_optimizer,
                                     cost_optimizer=cost_optimizer,
                                     params=tree_optimizer['params'],
                                     device=self.policy_device)

    def forward(self, obs: Union[th.Tensor, np.ndarray], deterministic: bool = False,
                requires_grad: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """
        Forward pass in all the networks (actor and critic)

        :param obs: Observation
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, cost value, value and log probability of the action
        """
        distribution, values, costs = self._get_action_dist_from_obs(obs, requires_grad)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions, costs, values, log_prob

    def _get_action_dist_from_obs(self, obs: Union[th.Tensor, np.ndarray],
                                  requires_grad: bool = True) -> Distribution:
        """
        Retrieve the action distribution, values and cost values for the given observations.

        :param obs: Observation
        :return: (action distribution, values, cost values)
        """
        mean_actions, values, costs = self.model(obs, requires_grad, tensor=True)
        if self.logits_dim == 1 and mean_actions.ndim == 1:
            mean_actions = mean_actions.reshape((len(mean_actions), self.logits_dim))

        if isinstance(self.action_dist, DiagGaussianDistribution):
            dist = self.action_dist.proba_distribution(mean_actions, self.log_std), values, costs
        elif isinstance(self.action_dist, CategoricalDistribution):
            dist = self.action_dist.proba_distribution(action_logits=mean_actions), values, costs
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            dist = self.action_dist.proba_distribution(action_logits=mean_actions), values, costs
        elif isinstance(self.action_dist, BernoulliDistribution):
            dist = self.action_dist.proba_distribution(action_logits=mean_actions), values, costs
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            raise NotImplementedError
        else:
            raise ValueError("Invalid action distribution")
        return dist

    def get_schedule_learning_rates(self) -> Tuple[float, float, float]:
        lrs = self.model.get_schedule_learning_rates()
        # lrs is a numpy array for each optimizer
        if len(lrs) == 1:
            policy_lr = lrs[0]
            value_lr = 0.0
            cost_lr = 0.0
        else:
            policy_lr, value_lr, cost_lr = lrs
        return policy_lr, value_lr, cost_lr

    def _predict(self, observation: Union[th.Tensor, np.ndarray], deterministic: bool = False,
                 requires_grad: bool = False) -> th.Tensor:
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy
        """
        return self.get_distribution(obs=observation, requires_grad=requires_grad).get_actions(deterministic=deterministic)

    def predict(
        self,
        observation: Union[np.ndarray, Dict[str, np.ndarray]],
        state: Optional[Tuple[np.ndarray, ...]] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        """
        Get the policy action from an observation (and optional hidden state).
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :param state: The last hidden states (can be None, used in recurrent policies)
        :param episode_start: The last masks (can be None, used in recurrent policies)
            this correspond to beginning of episodes,
            where the hidden states of the RNN must be reset.
        :param deterministic: Whether or not to return deterministic actions.
        :return: the model's action and the next hidden state
            (used in recurrent policies)
        """
        # Switch to eval mode (this affects batch norm / dropout)
        self.set_training_mode(False)

        vectorized_env = None
        if not self.is_categorical:
            observation, vectorized_env = self.obs_to_tensor(observation)
        vectorized_env = is_vectorized_observation(observation, self.observation_space)

        with th.no_grad():
            actions = self._predict(observation, deterministic=deterministic, requires_grad=False)
        # Convert to numpy, and reshape to the original action shape
        actions = actions.cpu().numpy().reshape((-1, *self.action_space.shape))

        if isinstance(self.action_space, spaces.Box):
            # Actions could be on arbitrary scale, so clip the actions to avoid
            # out of bound error (e.g. if sampling from a Gaussian distribution)
            actions = np.clip(actions, self.action_space.low, self.action_space.high)

        # Remove batch dimension if needed
        if not vectorized_env:
            actions = actions.squeeze(axis=0)

        return actions, state

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor,
                         requires_grad: bool = True) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs:
        :param actions:
        :return: estimated cost value, estimated value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        distribution, values, costs = self._get_action_dist_from_obs(obs, requires_grad=requires_grad)
        log_prob = distribution.log_prob(actions)
        return costs, values, log_prob, distribution.entropy()

    def get_distribution(self, obs: Union[th.Tensor, np.ndarray], requires_grad: bool = False) -> Distribution:
        """
        Get the current policy distribution given the observations.

        :param obs:
        :return: the action distribution.
        """
        distribution, _, _ = self._get_action_dist_from_obs(obs, requires_grad=requires_grad)
        return distribution

    def get_iteration(self):
        return self.model.get_iteration()

    def get_total_iterations(self):
        return self.model.get_total_iterations()

    def get_num_trees(self):
        return self.model.get_num_trees()

    def predict_costs(self, obs: Union[th.Tensor, np.ndarray], requires_grad: bool = True) -> th.Tensor:
        """
        Get the estimated cost values according to the current policy given the observations.

        :param obs:
        :return: the estimated cost values.
        """
        return self.model.predict_cost(obs, requires_grad, tensor=True)

    def predict_values(self, obs: Union[th.Tensor, np.ndarray], requires_grad: bool = True) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs:
        :return: the estimated values.
        """
        return self.model.predict_values(obs, requires_grad, tensor=True)

    def get_params(self):
        return self.model.get_params()

    def get_grads(self):    
        return self.model.get_grads()

    def step(self,
             observations: Optional[Union[np.ndarray, th.Tensor]] = None,
             policy_grad_clip: float = None,
             value_grad_clip: float = None,
             cost_grad_clip: float = None,
             safety_labels: Optional[Union[np.ndarray, th.Tensor]] = None,
             cost_grads: Optional[Union[np.ndarray, th.Tensor]] = None,
             policy_grads: Optional[Union[np.ndarray, th.Tensor]] = None,
             value_grads: Optional[Union[np.ndarray, th.Tensor]] = None,
             ) -> None:

        return self.model.step(observations=observations, policy_grad_clip=policy_grad_clip,
                               value_grad_clip=value_grad_clip, cost_grad_clip=cost_grad_clip,
                               obj_labels=safety_labels,
                               policy_grads=policy_grads, value_grads=value_grads, cost_grads=cost_grads)


class MlpExtractor(nn.Module):
    """
    Constructs an MLP that receives the output from a previous features extractor (i.e. a CNN) or directly
    the observations (if no features extractor is applied) as an input and outputs a latent representation
    for the policy, value and cost networks.

    The ``net_arch`` parameter allows to specify the amount and size of the hidden layers.
    It can be in either of the following forms:
    1. ``dict(vf=[<list of layer sizes>], pi=[<list of layer sizes>], cf=[<list of layer sizes>])``: to specify
        the amount and size of the layers in the policy, value and cost nets individually. If it is missing any of
        the keys (pi, vf or cf), zero layers will be considered for that key.
    2. ``[<list of layer sizes>]``: "shortcut" in case the amount and size of the layers
        in the policy, value and cost nets are the same. Same as ``dict(vf=int_list, pi=int_list, cf=int_list)``.

    .. note::
        If a key is not specified or an empty list is passed ``[]``, a linear network will be used.

    :param feature_dim: Dimension of the feature vector (can be the output of a CNN)
    :param net_arch: The specification of the policy and value networks.
        See above for details on its formatting.
    :param activation_fn: The activation function to use for the networks.
    :param device: PyTorch device.
    """

    def __init__(
        self,
        feature_dim: int,
        net_arch: Union[List[int], Dict[str, List[int]]],
        activation_fn: Type[nn.Module],
        device: Union[th.device, str] = "auto",
    ) -> None:
        super().__init__()
        device = get_device(device)
        policy_net: List[nn.Module] = []
        value_net: List[nn.Module] = []
        cost_net: List[nn.Module] = []
        last_layer_dim_pi = feature_dim
        last_layer_dim_vf = feature_dim
        last_layer_dim_cf = feature_dim

        if isinstance(net_arch, dict):
            pi_layers_dims = net_arch.get("pi", [])
            vf_layers_dims = net_arch.get("vf", [])
            cf_layers_dims = net_arch.get("cf", [])
        else:
            pi_layers_dims = vf_layers_dims = cf_layers_dims = net_arch
        for curr_layer_dim in pi_layers_dims:
            policy_net.append(nn.Linear(last_layer_dim_pi, curr_layer_dim))
            policy_net.append(activation_fn())
            last_layer_dim_pi = curr_layer_dim
        for curr_layer_dim in vf_layers_dims:
            value_net.append(nn.Linear(last_layer_dim_vf, curr_layer_dim))
            value_net.append(activation_fn())
            last_layer_dim_vf = curr_layer_dim
        for curr_layer_dim in cf_layers_dims:
            cost_net.append(nn.Linear(last_layer_dim_cf, curr_layer_dim))
            cost_net.append(activation_fn())
            last_layer_dim_cf = curr_layer_dim

        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf
        self.latent_dim_cf = last_layer_dim_cf

        self.policy_net = nn.Sequential(*policy_net).to(device)
        self.value_net = nn.Sequential(*value_net).to(device)
        self.cost_net = nn.Sequential(*cost_net).to(device)

    def forward(self, features: th.Tensor) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        :return: latent_policy, latent_value, latent_cost of the specified network.
        """
        return self.forward_actor(features), self.forward_critic(features), self.forward_cost_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)
    
    def forward_cost_critic(self, features: th.Tensor) -> th.Tensor:
        return self.cost_net(features)
    
class CostActorCriticPolicy(ActorCriticPolicy):
    """
    Actor-critic policy with an additional cost-value head.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy, value and cost networks.
    :param activation_fn: Activation function
    :param ortho_init: Whether to use or not orthogonal initialization
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,) when using gSDE
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this allows to ensure boundaries when using gSDE.
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param share_features_extractor: If True, the features extractor is shared between the policy, value and cost networks.
    :param normalize_images: Whether to normalize images or not,
         dividing by 255.0 (True by default)
    :param optimizer_class: The optimizer to use,
        ``th.optim.Adam`` by default
    :param optimizer_kwargs: Additional keyword arguments,
        excluding the learning rate, to pass to the optimizer
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
    ):
        
        BasePolicy.__init__(
            self,
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=squash_output,
            normalize_images=normalize_images,
        )
        
        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            # Small values to avoid NaN in Adam optimizer
            if optimizer_class == th.optim.Adam:
                optimizer_kwargs["eps"] = 1e-5

        if isinstance(net_arch, list) and len(net_arch) > 0 and isinstance(net_arch[0], dict):
            warnings.warn(
                (
                    "As shared layers in the mlp_extractor are removed since SB3 v1.8.0, "
                    "you should now pass directly a dictionary and not a list "
                    "(net_arch=dict(pi=..., vf=...) instead of net_arch=[dict(pi=..., vf=...)])"
                ),
            )
            net_arch = net_arch[0]

        # Default network architecture, from stable-baselines
        if net_arch is None:
            if features_extractor_class == NatureCNN:
                net_arch = []
            else:
                net_arch = dict(pi=[64, 64], vf=[64, 64], cf=[64, 64])

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.ortho_init = ortho_init

        self.share_features_extractor = share_features_extractor
        self.features_extractor = self.make_features_extractor()
        self.features_dim = self.features_extractor.features_dim
        if self.share_features_extractor:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.features_extractor
            self.cf_features_extractor = self.features_extractor
        else:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.make_features_extractor()
            self.cf_features_extractor = self.make_features_extractor()

        self.log_std_init = log_std_init
        dist_kwargs = None
        # Keyword arguments for gSDE distribution
        if use_sde:
            dist_kwargs = {
                "full_std": full_std,
                "squash_output": squash_output,
                "use_expln": use_expln,
                "learn_features": False,
            }

        self.use_sde = use_sde
        self.dist_kwargs = dist_kwargs

        # Action distribution
        self.action_dist = make_proba_distribution(action_space, use_sde=use_sde, dist_kwargs=dist_kwargs)

        self._build(lr_schedule)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()

        default_none_kwargs = self.dist_kwargs or collections.defaultdict(lambda: None)

        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                use_sde=self.use_sde,
                log_std_init=self.log_std_init,
                squash_output=default_none_kwargs["squash_output"],
                full_std=default_none_kwargs["full_std"],
                use_expln=default_none_kwargs["use_expln"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                ortho_init=self.ortho_init,
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
            )
        )
        return data

    def reset_noise(self, n_envs: int = 1) -> None:
        """
        Sample new weights for the exploration matrix.

        :param n_envs:
        """
        assert isinstance(self.action_dist, StateDependentNoiseDistribution), "reset_noise() is only available when using gSDE"
        self.action_dist.sample_weights(self.log_std, batch_size=n_envs)

    def _build_mlp_extractor(self) -> None:
        """
        Create the policy and value networks.
        Part of the layers can be shared.
        """
        # Note: If net_arch is None and some features extractor is used,
        #       net_arch here is an empty list and mlp_extractor does not
        #       really contain any layers (acts like an identity module).
        self.mlp_extractor = MlpExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        """
        Create the networks and the optimizer.

        :param lr_schedule: Learning rate schedule
            lr_schedule(1) is the initial learning rate
        """
        self._build_mlp_extractor()

        latent_dim_pi = self.mlp_extractor.latent_dim_pi

        if isinstance(self.action_dist, DiagGaussianDistribution):
            self.action_net, self.log_std = self.action_dist.proba_distribution_net(
                latent_dim=latent_dim_pi, log_std_init=self.log_std_init
            )
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            self.action_net, self.log_std = self.action_dist.proba_distribution_net(
                latent_dim=latent_dim_pi, latent_sde_dim=latent_dim_pi, log_std_init=self.log_std_init
            )
        elif isinstance(self.action_dist, (CategoricalDistribution, MultiCategoricalDistribution, BernoulliDistribution)):
            self.action_net = self.action_dist.proba_distribution_net(latent_dim=latent_dim_pi)
        else:
            raise NotImplementedError(f"Unsupported distribution '{self.action_dist}'.")

        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.cost_net = nn.Linear(self.mlp_extractor.latent_dim_cf, 1)
        # Init weights: use orthogonal initialization
        # with small initial weight for the output
        if self.ortho_init:
            # TODO: check for features_extractor
            # Values from stable-baselines.
            # features_extractor/mlp values are
            # originally from openai/baselines (default gains/init_scales).
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,
                self.value_net: 1,
                self.cost_net: 1,
            }
            if not self.share_features_extractor:
                # Note(antonin): this is to keep SB3 results
                # consistent, see GH#1148
                del module_gains[self.features_extractor]
                module_gains[self.pi_features_extractor] = np.sqrt(2)
                module_gains[self.vf_features_extractor] = np.sqrt(2)
                module_gains[self.cf_features_extractor] = np.sqrt(2)

            for module, gain in module_gains.items():
                module.apply(partial(self.init_weights, gain=gain))

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def forward(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """
        Forward pass in all the networks (actor and critic)

        :param obs: Observation
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, value, cost value and log probability of the action
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf, latent_cf = self.mlp_extractor(features)
        else:
            pi_features, vf_features, cf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
            latent_cf = self.mlp_extractor.forward_cost_critic(cf_features)
        # Evaluate the values for the given observations
        values = self.value_net(latent_vf)
        costs = self.cost_net(latent_cf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, costs, log_prob

    def extract_features(self, obs: th.Tensor) -> Union[th.Tensor, Tuple[th.Tensor, th.Tensor, th.Tensor]]:
        """
        Preprocess the observation if needed and extract features.

        :param obs: Observation
        :return: the output of the features extractor(s)
        """
        if self.share_features_extractor:
            return BasePolicy.extract_features(self, obs, self.features_extractor)
        else:
            pi_features = BasePolicy.extract_features(self, obs, self.pi_features_extractor)
            vf_features = BasePolicy.extract_features(self, obs, self.vf_features_extractor)
            cf_features = BasePolicy.extract_features(self, obs, self.cf_features_extractor)
            return pi_features, vf_features, cf_features

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> Distribution:
        """
        Retrieve action distribution given the latent codes.

        :param latent_pi: Latent code for the actor
        :return: Action distribution
        """
        mean_actions = self.action_net(latent_pi)

        if isinstance(self.action_dist, DiagGaussianDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std)
        elif isinstance(self.action_dist, CategoricalDistribution):
            # Here mean_actions are the logits before the softmax
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            # Here mean_actions are the flattened logits
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, BernoulliDistribution):
            # Here mean_actions are the logits (before rounding to get the binary actions)
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std, latent_pi)
        else:
            raise ValueError("Invalid action distribution")

    def _get_action_dist_from_latent_and_network(self, latent_pi: th.Tensor, action_net: nn.Module) -> Distribution:
        """
        Retrieve action distribution given the latent codes.

        :param latent_pi: Latent code for the actor
        :param action_net: Action head to apply to ``latent_pi``
        :return: Action distribution
        """
        mean_actions = action_net(latent_pi)

        if isinstance(self.action_dist, DiagGaussianDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std)
        elif isinstance(self.action_dist, CategoricalDistribution):
            # Here mean_actions are the logits before the softmax
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            # Here mean_actions are the flattened logits
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, BernoulliDistribution):
            # Here mean_actions are the logits (before rounding to get the binary actions)
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std, latent_pi)
        else:
            raise ValueError("Invalid action distribution")

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy
        """
        return self.get_distribution(observation).get_actions(deterministic=deterministic)

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor) -> Tuple[th.Tensor, th.Tensor, Optional[th.Tensor]]:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation
        :param actions: Actions
        :return: estimated value, estimated cost value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf, latent_cf = self.mlp_extractor(features)
        else:
            pi_features, vf_features, cf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
            latent_cf = self.mlp_extractor.forward_cost_critic(cf_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        costs = self.cost_net(latent_cf)
        entropy = distribution.entropy()
        return values, costs, log_prob, entropy

    def get_distribution(self, obs: th.Tensor) -> Distribution:
        """
        Get the current policy distribution given the observations.

        :param obs:
        :return: the action distribution.
        """
        features = BasePolicy.extract_features(self, obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self._get_action_dist_from_latent(latent_pi)
    
    def get_distribution_from_extractor(self, obs: th.Tensor, mlp_extractor: MlpExtractor, action_net: nn.Module) -> Distribution:
        """
        Get the policy distribution given the observations, using the given
        ``mlp_extractor`` and ``action_net`` (e.g. a frozen copy of the old policy).

        :param obs:
        :param mlp_extractor: MLP extractor whose actor branch is used
        :param action_net: Action head
        :return: the action distribution.
        """
        features = BasePolicy.extract_features(self, obs, self.pi_features_extractor)
        latent_pi = mlp_extractor.forward_actor(features)
        return self._get_action_dist_from_latent_and_network(latent_pi, action_net)

    def predict_values(self, obs: th.Tensor) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation
        :return: the estimated values.
        """
        features = BasePolicy.extract_features(self, obs, self.vf_features_extractor)
        latent_vf = self.mlp_extractor.forward_critic(features)
        return self.value_net(latent_vf)
    
    def predict_costs(self, obs: th.Tensor) -> th.Tensor:
        """
        Get the estimated cost values according to the current policy given the observations.

        :param obs: Observation
        :return: the estimated cost values.
        """
        features = BasePolicy.extract_features(self, obs, self.cf_features_extractor)
        latent_cf = self.mlp_extractor.forward_cost_critic(features)
        return self.cost_net(latent_cf)