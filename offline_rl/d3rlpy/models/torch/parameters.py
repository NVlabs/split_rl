##############################################################################
# This file is part of d3rlpy v2.8.1 (https://github.com/takuseno/d3rlpy).
# Copyright (c) 2021 Takuma Seno. All rights reserved.
#
# Licensed under the MIT License (see LICENSES/D3RLPY-MIT-LICENSE).
##############################################################################

from typing import NoReturn

import torch
from torch import nn

__all__ = ["Parameter", "get_parameter"]


class Parameter(nn.Module):  # type: ignore
    _parameter: nn.Parameter

    def __init__(self, data: torch.Tensor):
        super().__init__()
        self._parameter = nn.Parameter(data)

    def forward(self) -> NoReturn:
        raise NotImplementedError(
            "Parameter does not support __call__. Use parameter property "
            "instead."
        )

    def __call__(self) -> NoReturn:
        raise NotImplementedError(
            "Parameter does not support __call__. Use parameter property "
            "instead."
        )


def get_parameter(parameter: Parameter) -> nn.Parameter:
    return next(parameter.parameters())
