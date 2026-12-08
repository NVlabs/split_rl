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
##############################################################################

import time
from typing import Any, Callable, Dict, List, Optional, OrderedDict, Tuple, SupportsFloat

import gymnasium as gym
import numpy as np
from gbrl.common.utils import categorical_dtype
from gymnasium.core import ActType, ObsType
from minigrid.core.constants import IDX_TO_COLOR, STATE_TO_IDX
from env.safety.utils import IDX_TO_OBJECT
from minigrid.wrappers import FullyObsWrapper, ObservationWrapper
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env.patch_gym import _patch_env
from stable_baselines3.common.vec_env.util import obs_space_info


IDX_TO_STATE = {v: k for k, v in STATE_TO_IDX.items()}


class MiniGridCategoricalObservationWrapper(ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        self.image_shape = self.observation_space['image'].shape
        self.flattened_shape = self.image_shape[0]*self.image_shape[1] + 1
        if not isinstance(env, FullyObsWrapper):
            self.flattened_shape += 1
        self.is_mixed = False
        env.is_categorical = True
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(self.flattened_shape, ), dtype=np.float32)

    def observation(self, observation):
        categorical_array = np.empty(self.flattened_shape, dtype=categorical_dtype if not self.is_mixed else object)
        for i in range(self.image_shape[0]):
            for j in range(self.image_shape[1]):
                if isinstance(self.env, FullyObsWrapper) and \
                   str(IDX_TO_OBJECT[observation['image'][i, j, 0]]) == 'agent':
                    category = f"{str(IDX_TO_OBJECT[observation['image'][i, j, 0]])}," + \
                               f"{str(IDX_TO_COLOR[observation['image'][i, j, 1]])}," + \
                               f"{str(observation['image'][i, j, 2])}"
                else:
                    category = f"{str(IDX_TO_OBJECT[observation['image'][i, j, 0]])}," \
                               f"{str(IDX_TO_COLOR[observation['image'][i, j, 1]])}," \
                               f"{str(IDX_TO_STATE[observation['image'][i, j, 2]])}"
                categorical_array[i*self.image_shape[1] + j] = category.encode('utf-8')
        categorical_array[self.image_shape[0]*self.image_shape[1]] = str(observation['direction']).encode('utf-8')
        categorical_array[self.image_shape[0]*self.image_shape[1] + 1] = observation['mission'].encode('utf-8')
        return np.ascontiguousarray(categorical_array)

    def reset(self, seed: int = None):
        observation, info = self.env.reset(seed=seed)
        return self.observation(observation), info


class CostMonitor(Monitor):
    def __init__(        self,
        env: gym.Env,
        filename: Optional[str] = None,
        allow_early_resets: bool = True,
        reset_keywords: Tuple[str, ...] = (),
        info_keywords: Tuple[str, ...] = (),
        override_existing: bool = True,):

        super().__init__(env, filename, allow_early_resets, reset_keywords, info_keywords, override_existing)
        self.costs: List[float] = []
        self.scalarizations = []
        self.cost_limit = 0.1

    def reset(self, **kwargs) -> Tuple[ObsType, Dict[str, Any]]:
        self.costs = []
        self.scalarizations = []
        return super().reset(**kwargs)

    def step(self, action: ActType) -> Tuple[ObsType, SupportsFloat, bool, bool, Dict[str, Any]]:
        """
        Step the environment with the given action

        :param action: the action
        :return: observation, reward, terminated, truncated, information
        """
        if self.needs_reset:
            raise RuntimeError("Tried to step environment that needs reset")
        observation, reward, terminated, truncated, info = self.env.step(action)
        cost = info.get('cost', 0.0)
        
        def get_scalarization(reward: float, cost: float, cost_limit: float) -> float:
            if cost <= cost_limit:
                return reward
            else:
                return -cost - 1.5
            
        self.rewards.append(float(reward))
        self.costs.append(float(cost))
        self.scalarizations.append(get_scalarization(float(reward), float(cost), self.cost_limit))
        if terminated or truncated:
            self.needs_reset = True
            ep_rew = sum(self.rewards)
            ep_cost = sum(self.costs)
            ep_len = len(self.rewards)
            ep_scalarization = sum(self.scalarizations)
            ep_info = {"r": round(ep_rew, 6), "c": round(ep_cost, 6), "s": round(ep_scalarization, 6), "l": ep_len, "t": round(time.time() - self.t_start, 6)}
            for key in self.info_keywords:
                ep_info[key] = info[key]
            self.episode_returns.append(ep_rew)
            self.episode_lengths.append(ep_len)
            self.episode_times.append(time.time() - self.t_start)
            ep_info.update(self.current_reset_info)
            if self.results_writer:
                self.results_writer.write_row(ep_info)
            info["episode"] = ep_info
        self.total_steps += 1
        return observation, reward, terminated, truncated, info


class CategoricalDummyVecEnv(DummyVecEnv):
    """
    Creates a simple vectorized wrapper for multiple environments, calling each environment in sequence on the current
    Python process. This is useful for computationally simple environment such as ``Cartpole-v1``,
    as the overhead of multiprocess or multithread outweighs the environment computation time.
    This can also be used for RL methods that
    require a vectorized environment, but that you want a single environments to train with.

    :param env_fns: a list of functions
        that return environments to vectorize
    :raises ValueError: If the same environment instance is passed as the output of two or more different env_fn.
    """

    actions: np.ndarray

    def __init__(self, env_fns: List[Callable[[], gym.Env]], is_mixed: bool = False, **kwargs):
        self.envs = [_patch_env(fn()) for fn in env_fns]
        if len(set([id(env.unwrapped) for env in self.envs])) != len(self.envs):
            raise ValueError(
                "You tried to create multiple environments, but the function to create them returned the same instance "
                "instead of creating different objects. "
                "You are probably using `make_vec_env(lambda: env)` or `DummyVecEnv([lambda: env] * n_envs)`. "
                "You should replace `lambda: env` by a `make_env` function that "
                "creates a new instance of the environment at every call "
                "(using `gym.make()` for instance). You can take a look at the documentation for an example. "
            )
        env = self.envs[0]
        super().__init__(env_fns)
        obs_space = env.observation_space
        self.keys, shapes, _ = obs_space_info(obs_space)
        self.is_mixed = is_mixed or (hasattr(env, 'is_mixed') and env.is_mixed)
        self.is_categorical = True

        self.buf_obs = OrderedDict([(k, np.zeros((self.num_envs, *tuple(shapes[k])),
                                                 dtype=object if self.is_mixed else categorical_dtype)) for
                                    k in self.keys])

