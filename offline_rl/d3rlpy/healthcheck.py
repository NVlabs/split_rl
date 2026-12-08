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
# Portions of this file are adapted from d3rlpy v2.8.1
# (https://github.com/takuseno/d3rlpy),
# Copyright (c) 2021 Takuma Seno, MIT License (see LICENSES/D3RLPY-MIT-LICENSE).
##############################################################################

__all__ = ["run_healthcheck"]


def run_healthcheck() -> None:
    _check_gym()
    _check_pytorch()


def _check_gym() -> None:
    import gymnasium
    from gym.version import VERSION

    if VERSION < "0.26.0":
        raise ValueError(
            "Gym version is too outdated. "
            "Please upgrade Gym to 0.26.0 or later."
        )

    if gymnasium.__version__ < "1.0.0":
        raise ValueError(
            "Gymnasium version is too outdated. "
            "Please upgrade Gymnasium to 1.0.0 or later."
        )


def _check_pytorch() -> None:
    import torch

    if torch.__version__ < "2.0.0":
        raise ValueError(
            "PyTorch version is too outdated. "
            "Please upgrade PyTorch to 2.0.0 or later."
        )
