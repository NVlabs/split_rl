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

"""CityLearn environment wrappers for constrained RL experiments.

Three CMDP scenarios are provided (all share the same price-weighted reward):

**Arbitrage vs Buffer** (``arbitrage_vs_buffer``):
   cost   = battery depletion (mean SOC below safety threshold),
   label  = in-peak and (high price or emergency-low SOC).

**Demand Response** (``demand_response``):
   cost   = SOC deficit during pre-announced grid events,
   label  = inside an event window.

**Solar Ramp Reserve** (``solar_ramp_reserve``):
   cost   = reserve deficit during post-sunset buffer windows,
   label  = inside a pre-sunset prep or post-sunset buffer window.

All share ``CityLearnBaseWrapper`` (base.py) which provides price-weighted
electricity-cost reward and raw building-state helpers.  All scenario
wrappers live in scenarios.py.

Usage from train.py
-------------------
Pass ``--env_type citylearn`` and select the scenario via ``env_kwargs``:

    --env_kwargs '{"scenario": "arbitrage_vs_buffer"}'   # default
    --env_kwargs '{"scenario": "demand_response"}'
    --env_kwargs '{"scenario": "solar_ramp_reserve"}'
"""

from env.citylearn.scenarios import (
    make_arbitrage_vs_buffer_vec_env,
    make_demand_response_vec_env,
    make_solar_ramp_reserve_vec_env,
)

SCENARIO_VEC_FACTORIES = {
    "arbitrage_vs_buffer": make_arbitrage_vs_buffer_vec_env,
    "demand_response": make_demand_response_vec_env,
    "solar_ramp_reserve": make_solar_ramp_reserve_vec_env,
}

__all__ = ["SCENARIO_VEC_FACTORIES"]
