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

"""Client for Atari environments that run in a separate, CPU-only process.

The Atari scripts load models on CUDA. To keep the GPL-2.0 Arcade Learning
Environment (``ale_py``) out of that process, every Atari environment is
created and stepped in ``worker.py``, a separate Python process that never
imports torch or CUDA. This module talks to it over pipes using only the
standard library and numpy, and never imports ``ale_py`` or ``gymnasium``.
"""

import os
import pickle
import subprocess
import sys
from typing import Optional

import numpy as np

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")


class AtariSubprocVecEnv:
    """Vectorized Atari environments that live in an ALE worker process.

    :param env_id: Gymnasium Atari env ID (e.g. ``QbertNoFrameskip-v4``).
    :param n_envs: Number of envs; env ``i`` is seeded with ``seed + i``.
    :param seed: Base seed.
    :param preprocessing: ``"sb3"`` for SB3's ``AtariWrapper`` (+ frame
        stacking when ``n_stack > 1``), or ``"gymnasium"`` for gymnasium's
        ``AtariPreprocessing`` + ``FrameStackObservation`` (CleanRL experts).
    :param env_kwargs: Keyword arguments for ``gymnasium.make``.
    :param wrapper_kwargs: Keyword arguments for the preprocessing wrapper.
    :param n_stack: Channels-last frame stack size (``"sb3"`` only), matching
        SB3's ``VecFrameStack``.
    :param return_obs: Return pixel observations. Set to False when only the
        RAM is needed.
    """

    def __init__(
        self,
        env_id: str,
        n_envs: int = 1,
        seed: int = 0,
        preprocessing: str = "sb3",
        env_kwargs: Optional[dict] = None,
        wrapper_kwargs: Optional[dict] = None,
        n_stack: int = 1,
        return_obs: bool = True,
    ):
        if "ale_py" in sys.modules:
            raise RuntimeError(
                "ale_py is loaded in this process; Atari environments must only "
                "run in the ALE worker process.")
        worker_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        self._proc = subprocess.Popen(
            [sys.executable, _WORKER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=worker_env,
        )
        self._request(dict(
            env_id=env_id, n_envs=n_envs, seed=seed,
            preprocessing=preprocessing,
            env_kwargs=env_kwargs or {}, wrapper_kwargs=wrapper_kwargs or {},
            n_stack=n_stack, return_obs=return_obs,
        ))

    def _request(self, msg):
        if self._proc is None:
            raise RuntimeError("ALE worker is closed")
        try:
            pickle.dump(msg, self._proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
            self._proc.stdin.flush()
            status, payload = pickle.load(self._proc.stdout)
        except (EOFError, BrokenPipeError) as e:
            code = self._proc.poll()
            raise RuntimeError(f"ALE worker exited unexpectedly (code {code})") from e
        if status == "error":
            raise RuntimeError(f"ALE worker error:\n{payload}")
        return payload

    def reset(self):
        """Reset all envs. Returns ``(obs, rams)``; ``obs`` is None if
        ``return_obs`` is False and ``rams`` is ``(n_envs, 128)`` uint8."""
        return self._request(("reset", None))

    def step(self, actions: Optional[np.ndarray] = None):
        """Step all envs; ``actions=None`` samples each env's action space.

        Finished envs are reset immediately, so ``obs`` and ``rams`` of a done
        env belong to the first state of its next episode.

        Returns ``(obs, rewards, dones, actions, rams)``.
        """
        if actions is not None:
            actions = np.asarray(actions, dtype=np.int64)
        return self._request(("step", actions))

    def close(self):
        if self._proc is None:
            return
        try:
            self._request(("close", None))
        except RuntimeError:
            pass
        for stream in (self._proc.stdin, self._proc.stdout):
            stream.close()
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._proc = None

    def __del__(self):
        if getattr(self, "_proc", None) is not None:
            self._proc.kill()
