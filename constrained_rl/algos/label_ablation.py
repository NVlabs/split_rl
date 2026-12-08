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

from typing import Tuple

import numpy as np


def apply_label_noise(
    labels: np.ndarray,
    prob: float,
    rng: np.random.Generator,
    n_label_values: int = 2,
) -> Tuple[np.ndarray, float]:
    """Redraw each label uniformly from {0, ..., n_label_values - 1} with probability ``prob``.

    :param labels: scalar guidance labels
    :param prob: probability of redrawing a label
    :param rng: random generator
    :param n_label_values: number of label values
    :return: (noisy labels, fraction of labels changed)
    """
    labels = np.asarray(labels, dtype=np.float32)
    if prob <= 0.0:
        return labels, 0.0

    corrupt = rng.random(labels.shape) < prob
    if not corrupt.any():
        return labels, 0.0

    redrawn = rng.integers(0, n_label_values, size=labels.shape).astype(np.float32)
    noisy = np.where(corrupt, redrawn, labels)
    return noisy, float(np.mean(noisy != labels))
