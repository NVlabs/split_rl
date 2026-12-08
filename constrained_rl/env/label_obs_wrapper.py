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

from typing import Any, Dict, List

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvWrapper

LABEL_KEY = "safety_label"


class VecLabelObsWrapper(VecEnvWrapper):
    """Concatenate a one-hot guidance label onto every observation.

    :param venv: the vectorized environment to wrap
    :param n_label_values: number of label values
    """

    def __init__(self, venv: VecEnv, n_label_values: int = 2):
        obs_space = venv.observation_space
        if not isinstance(obs_space, spaces.Box) or len(obs_space.shape) != 1:
            raise ValueError(
                "VecLabelObsWrapper expects a flat Box observation space, got "
                f"{obs_space}."
            )

        self._categorical = bool(getattr(venv, 'is_categorical', False)
                                 or getattr(venv, 'is_mixed', False))

        low = np.concatenate([obs_space.low, np.zeros(n_label_values, dtype=obs_space.dtype)])
        high = np.concatenate([obs_space.high, np.ones(n_label_values, dtype=obs_space.dtype)])
        super().__init__(venv, observation_space=spaces.Box(low=low, high=high, dtype=obs_space.dtype))

        self.n_label_values = n_label_values
        if self._categorical:
            self.is_categorical = True
            self.is_mixed = True

    def _one_hot(self, labels: np.ndarray) -> np.ndarray:
        labels = np.clip(np.asarray(labels, dtype=np.int64), 0, self.n_label_values - 1)
        one_hot = np.zeros((labels.shape[0], self.n_label_values), dtype=np.float32)
        one_hot[np.arange(labels.shape[0]), labels] = 1.0
        return one_hot

    def _labels_from_infos(self, infos: List[Dict[str, Any]]) -> np.ndarray:
        return np.array([int(info.get(LABEL_KEY, 0)) for info in infos], dtype=np.int64)

    def _augment(self, obs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        one_hot = self._one_hot(labels)
        if not self._categorical:
            return np.concatenate([np.asarray(obs, dtype=np.float32), one_hot], axis=1)

        obs = np.asarray(obs)
        n_obs_cols = obs.shape[1]
        mixed = np.empty((obs.shape[0], n_obs_cols + self.n_label_values), dtype=object)
        mixed[:, :n_obs_cols] = obs
        mixed[:, n_obs_cols:] = one_hot.astype(np.float64)
        return np.ascontiguousarray(mixed)

    def reset(self) -> np.ndarray:
        obs = self.venv.reset()
        return self._augment(obs, np.zeros(self.num_envs, dtype=np.int64))

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        obs = self._augment(obs, self._labels_from_infos(infos))
        for info in infos:
            terminal = info.get("terminal_observation")
            if terminal is not None:
                dtype = object if self._categorical else np.float32
                info["terminal_observation"] = self._augment(
                    np.asarray(terminal, dtype=dtype).reshape(1, -1),
                    np.array([int(info.get(LABEL_KEY, 0))], dtype=np.int64),
                )[0]
        return obs, rewards, dones, infos
