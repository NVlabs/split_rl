##############################################################################
# This file is part of d3rlpy v2.8.1 (https://github.com/takuseno/d3rlpy).
# Copyright (c) 2021 Takuma Seno. All rights reserved.
#
# Licensed under the MIT License (see LICENSES/D3RLPY-MIT-LICENSE).
##############################################################################

from torch import nn

from ..torch_utility import GEGLU, Swish

__all__ = ["create_activation"]


def create_activation(activation_type: str) -> nn.Module:
    if activation_type == "relu":
        return nn.ReLU()
    elif activation_type == "gelu":
        return nn.GELU()
    elif activation_type == "tanh":
        return nn.Tanh()
    elif activation_type == "swish":
        return Swish()
    elif activation_type == "none":
        return nn.Identity()
    elif activation_type == "geglu":
        return GEGLU()
    raise ValueError("invalid activation_type.")
