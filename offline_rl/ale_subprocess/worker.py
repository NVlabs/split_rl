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

"""ALE worker process.

This is the only place in the repository that imports ``ale_py`` (GPL-2.0).
It is started by ``client.AtariSubprocVecEnv`` as a separate Python process
and runs on the CPU only: CUDA devices are hidden, and the worker refuses to
run if torch, JAX or TensorFlow end up imported. The parent (CUDA) process
sends commands and receives observations, rewards and RAM over stdin/stdout
pipes; it never loads ALE.

Run as a script (``python worker.py``), not as a package module, so that the
``ale_subprocess`` package and its parents are not imported here.

Environment semantics match the SB3 setup used for the paper
(``make_atari_env`` + ``VecFrameStack`` over a ``DummyVecEnv``): each env ``i``
is seeded with ``seed + i`` on its first reset only, its action space is
seeded with ``seed + i``, and an env that finishes an episode is reset
immediately, so the returned observation and RAM belong to the next episode.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pickle  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

import ale_py  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from atari_wrappers import AtariWrapper  # noqa: E402

gym.register_envs(ale_py)

_FORBIDDEN_MODULES = ("torch", "jax", "tensorflow")


def _check_no_gpu_frameworks():
    loaded = [m for m in _FORBIDDEN_MODULES if m in sys.modules]
    if loaded:
        raise RuntimeError(
            f"ALE worker must not load GPU frameworks, but found: {loaded}")


def _make_env(env_id, preprocessing, env_kwargs, wrapper_kwargs):
    if preprocessing == "sb3":
        # Same chain as stable_baselines3.common.env_util.make_atari_env
        env = gym.make(env_id, **env_kwargs)
        return AtariWrapper(env, **wrapper_kwargs)
    if preprocessing == "gymnasium":
        # CleanRL IMPALA-Net setup (Machado protocol, full action space)
        env = gym.make(env_id, **env_kwargs)
        env = gym.wrappers.AtariPreprocessing(env, **wrapper_kwargs)
        return gym.wrappers.FrameStackObservation(env, 4)
    raise ValueError(f"Unknown preprocessing '{preprocessing}'")


class _VecAtari:
    """Minimal DummyVecEnv (+ optional channels-last VecFrameStack) over ALE envs."""

    def __init__(self, env_id, n_envs, seed, preprocessing, env_kwargs,
                 wrapper_kwargs, n_stack, return_obs):
        self.envs = [_make_env(env_id, preprocessing, env_kwargs, wrapper_kwargs)
                     for _ in range(n_envs)]
        for i, env in enumerate(self.envs):
            env.action_space.seed(seed + i)
        self._seeds = [seed + i for i in range(n_envs)]
        self.n_stack = n_stack
        self.return_obs = return_obs
        self.stacked = None
        if n_stack > 1:
            shape = self.envs[0].observation_space.shape
            self.stacked = np.zeros(
                (n_envs, *shape[:-1], shape[-1] * n_stack),
                dtype=self.envs[0].observation_space.dtype)

    def _rams(self):
        return np.stack([env.unwrapped.ale.getRAM().copy() for env in self.envs])

    def _obs(self, obs):
        if not self.return_obs:
            return None
        if self.stacked is not None:
            return self.stacked.copy()
        return np.stack([np.asarray(o) for o in obs])

    def reset(self):
        obs = []
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=self._seeds[i])
            obs.append(o)
        # Seeds are only used for the first reset (as in SB3)
        self._seeds = [None] * len(self.envs)
        if self.stacked is not None:
            c = obs[0].shape[-1]
            self.stacked[...] = 0
            self.stacked[..., -c:] = np.stack(obs)
        return self._obs(obs), self._rams()

    def step(self, actions):
        n = len(self.envs)
        if actions is None:
            actions = [env.action_space.sample() for env in self.envs]
        actions = np.asarray(actions, dtype=np.int64).reshape(n)
        obs, rewards, dones = [], np.zeros(n, dtype=np.float32), np.zeros(n, dtype=bool)
        for i, env in enumerate(self.envs):
            o, r, terminated, truncated, _ = env.step(int(actions[i]))
            rewards[i] = float(r)
            dones[i] = terminated or truncated
            if dones[i]:
                o, _ = env.reset()
            obs.append(o)
        if self.stacked is not None:
            c = obs[0].shape[-1]
            self.stacked = np.roll(self.stacked, -c, axis=-1)
            for i in range(n):
                if dones[i]:
                    self.stacked[i] = 0
            self.stacked[..., -c:] = np.stack(obs)
        return self._obs(obs), rewards, dones, actions, self._rams()

    def close(self):
        for env in self.envs:
            env.close()


def _send(out, msg):
    pickle.dump(msg, out, protocol=pickle.HIGHEST_PROTOCOL)
    out.flush()


def main():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    # Keep stray prints from corrupting the protocol stream
    sys.stdout = sys.stderr

    venv = None
    try:
        spec = pickle.load(inp)
        venv = _VecAtari(**spec)
        _check_no_gpu_frameworks()
        _send(out, ("ok", None))
    except Exception:
        _send(out, ("error", traceback.format_exc()))
        return

    while True:
        try:
            cmd, arg = pickle.load(inp)
        except EOFError:
            break
        try:
            if cmd == "reset":
                result = venv.reset()
            elif cmd == "step":
                result = venv.step(arg)
            elif cmd == "close":
                venv.close()
                _send(out, ("ok", None))
                break
            else:
                raise ValueError(f"Unknown command '{cmd}'")
            _send(out, ("ok", result))
        except Exception:
            _send(out, ("error", traceback.format_exc()))


if __name__ == "__main__":
    main()
