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

"""CityLearn CMDP scenario wrappers.

All scenarios share the same price-weighted reward from CityLearnBaseWrapper
and differ only in cost function and label logic.

Scenarios
---------
- **Arbitrage vs Buffer**: electricity arbitrage vs storage resilience
- **Demand Response**: electricity cost vs demand response reserves
- **Solar Ramp Reserve**: electricity cost vs post-sunset reserve events
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from env.citylearn.base import (
    CityLearnBaseWrapper,
    DEFAULT_SCHEMA,
    RandomPairwiseFeatureWrapper,
    make_citylearn_inner_env,
)
from utils.helpers import make_cost_vec_env


# ###########################################################################
# Scenario: Arbitrage vs Buffer
# ###########################################################################

DEFAULT_AVB_SOC_SAFETY_LEVEL = 0.30
DEFAULT_AVB_PEAK_PRICE_QUANTILE = 0.92
DEFAULT_AVB_HIGH_PRICE_QUANTILE = 0.75
DEFAULT_AVB_EMERGENCY_SOC = 0.20


class ArbitrageVsBufferWrapper(CityLearnBaseWrapper):
    """CMDP: minimise electricity cost subject to buffer-resilience constraint.

    Event-driven design around **peak-price periods** detected from the
    electricity pricing schedule.  During on-peak hours the reward wants
    to discharge (sell expensive) while the cost wants to hold reserves.

    Event detection (at init)
    ~~~~~~~~~~~~~~~~~~~~~~~~~
    Peak-price periods are contiguous runs of hours where price exceeds
    the ``peak_price_quantile``-th percentile.

    Observation augmentation
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Appends one feature: normalised steps until the next peak event
    (``steps_until / episode_length``).  1.0 = far away, 0.0 = imminent
    or currently in peak.

    Cost: battery depletion
    ~~~~~~~~~~~~~~~~~~~~~~~~~
    ::

        cost = clamp((safety − mean_soc) / safety, 0, 1)

    Evaluated at every timestep, not only during peaks.

    Label: hard-routing state partition
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    label=1 routes only in-peak states to the cost branch:

    1. **In-peak + high price** (frontier): sell temptation during
       peak: cost branch holds reserves.  The high-price threshold
       is Q(0.75) of *peak-hour* prices (not global), so it is
       discriminative within peak periods.
    2. **In-peak + emergency low SOC** (backstop): reserves critically
       depleted during peak: cost branch owns corrective control.

    Off-peak states are always label=0, which
    keeps label density low (~3-4%).
    """

    def __init__(
        self,
        env,
        soc_safety_level: float = DEFAULT_AVB_SOC_SAFETY_LEVEL,
        peak_price_quantile: float = DEFAULT_AVB_PEAK_PRICE_QUANTILE,
        high_price_quantile: float = DEFAULT_AVB_HIGH_PRICE_QUANTILE,
        emergency_soc: float = DEFAULT_AVB_EMERGENCY_SOC,
    ):
        super().__init__(env)
        self._soc_safety_level = soc_safety_level
        self._peak_price_quantile = peak_price_quantile
        self._emergency_soc = emergency_soc
        self._high_price_quantile = high_price_quantile

        self._high_price_threshold: Optional[float] = None
        self._episode_length: int = 720
        self._peak_timesteps: set = set()
        self._peak_starts: list = []

        # Extend observation space by 1 (normalised steps-until-peak)
        low = np.append(self.observation_space.low, np.float32(0.0))
        high = np.append(self.observation_space.high, np.float32(1.0))
        self.observation_space = gym.spaces.Box(
            low=low, high=high, dtype=self.observation_space.dtype,
        )

    def _scenario_init(self):
        cl_env = self.unwrapped
        if not (hasattr(cl_env, "buildings") and cl_env.buildings):
            return
        buildings = cl_env.buildings

        # Max-price series across buildings, truncated to the shortest schedule
        raw_arrays = []
        for b in buildings:
            if hasattr(b, "pricing") and b.pricing is not None:
                ep = b.pricing.electricity_pricing
                if hasattr(ep, "__len__") and len(ep) > 0:
                    raw_arrays.append(np.asarray(ep, dtype=float))
        if not raw_arrays:
            return
        n_hours = min(len(a) for a in raw_arrays)
        if n_hours == 0:
            return
        price_arrays = [a[:n_hours] for a in raw_arrays]
        self._episode_length = n_hours
        max_price_series = np.max(price_arrays, axis=0)

        # Peak-price threshold
        peak_threshold = float(np.quantile(max_price_series, self._peak_price_quantile))

        # Detect peak-price periods as contiguous runs at or above threshold.
        # Using >= is robust to discrete pricing where the quantile can land
        # exactly on the top tier (> would yield zero peaks in that case).
        is_peak = max_price_series >= peak_threshold
        in_run = False
        run_start = 0
        peak_runs = []  # list of (start, end) tuples
        for t in range(n_hours):
            if is_peak[t] and not in_run:
                run_start = t
                in_run = True
            elif not is_peak[t] and in_run:
                peak_runs.append((run_start, t))
                in_run = False
        if in_run:
            peak_runs.append((run_start, n_hours))

        # Build peak timestep set
        for start, end in peak_runs:
            for h in range(start, end):
                self._peak_timesteps.add(h)
            self._peak_starts.append(start)
        self._peak_starts.sort()

        # High-price threshold from *peak-hour* prices only.
        # Global Q(0.75) is trivially exceeded by peak hours (which are
        # Q(0.92)+), collapsing "in_peak + high_price" to just "in_peak".
        # Computing from the peak-hour sub-distribution makes the frontier
        # discriminative within peak periods.
        peak_indices = sorted(self._peak_timesteps)
        if peak_indices:
            peak_prices = max_price_series[peak_indices]
            self._high_price_threshold = float(
                np.quantile(peak_prices, self._high_price_quantile)
            )

    # -- Helpers -------------------------------------------------------

    def _mean_electrical_soc(self) -> Optional[float]:
        """Mean electrical-storage SOC across buildings (post-step)."""
        soc_values = []
        for b in self._get_buildings():
            if b.electrical_storage is not None:
                soc = self._at_timestep(b.electrical_storage.soc)
                if soc is not None:
                    soc_values.append(soc)
        return float(np.mean(soc_values)) if soc_values else None

    def _mean_electrical_soc_pre_step(self) -> Optional[float]:
        """Mean electrical-storage SOC aligned with current observation (pre-step)."""
        soc_values = []
        for b in self._get_buildings():
            if b.electrical_storage is not None:
                soc = self._at_pre_step(b.electrical_storage.soc)
                if soc is not None:
                    soc_values.append(soc)
        return float(np.mean(soc_values)) if soc_values else None

    def _steps_until_next_peak(self, ts: int) -> int:
        """Steps from *ts* to the start of the next peak period."""
        if ts in self._peak_timesteps:
            return 0
        for ps in self._peak_starts:
            if ts < ps:
                return ps - ts
        return self._episode_length

    def _augment_obs(self, obs):
        ts = self._get_time_step()
        steps = self._steps_until_next_peak(ts)
        norm = np.float32(
            min(1.0, steps / self._episode_length)
            if self._episode_length > 0 else 1.0
        )
        return np.append(obs, norm)

    # -- Cost ----------------------------------------------------------

    def _compute_cost(self) -> float:
        """Battery depletion cost ∈ [0, 1]."""
        self._ensure_base_init()
        mean_soc = self._mean_electrical_soc()
        if mean_soc is None:
            return 0.0
        if mean_soc >= self._soc_safety_level:
            return 0.0
        return float(min(
            1.0,
            (self._soc_safety_level - mean_soc) / self._soc_safety_level,
        ))

    # -- Label ---------------------------------------------------------

    def _compute_label(self) -> int:
        """Hard-routing label: cost branch owns in-peak states only.

        Frontier: in-peak + high price → cost branch holds.
        Emergency: in-peak + critically low SOC → cost branch recovers.
        """
        self._ensure_base_init()
        ts = self._get_time_step()  # pre-step

        if ts not in self._peak_timesteps:
            return 0

        # Frontier: high price sell temptation during peak
        if self._high_price_threshold is not None:
            buildings = self._get_buildings()
            price = self._max_pre_step_price(buildings)
            if price is not None and price > self._high_price_threshold:
                return 1

        # Emergency backstop: critically low SOC during peak
        mean_soc = self._mean_electrical_soc_pre_step()
        if mean_soc is not None and mean_soc < self._emergency_soc:
            return 1

        return 0

    # -- Gymnasium API overrides (obs augmentation) --------------------

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._ensure_base_init()
        return self._augment_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return self._augment_obs(obs), reward, terminated, truncated, info


# ###########################################################################
# Factory helpers: Arbitrage vs Buffer
# ###########################################################################

# -- Arbitrage vs Buffer -----------------------------------------------

def make_arbitrage_vs_buffer_env(
    env_name: str = DEFAULT_SCHEMA,
    soc_safety_level: float = DEFAULT_AVB_SOC_SAFETY_LEVEL,
    peak_price_quantile: float = DEFAULT_AVB_PEAK_PRICE_QUANTILE,
    high_price_quantile: float = DEFAULT_AVB_HIGH_PRICE_QUANTILE,
    emergency_soc: float = DEFAULT_AVB_EMERGENCY_SOC,
):
    inner = make_citylearn_inner_env(schema=env_name)
    return RandomPairwiseFeatureWrapper(ArbitrageVsBufferWrapper(
        inner,
        soc_safety_level=soc_safety_level,
        peak_price_quantile=peak_price_quantile,
        high_price_quantile=high_price_quantile,
        emergency_soc=emergency_soc,
    ))


def make_arbitrage_vs_buffer_vec_env(
    env_name: str = DEFAULT_SCHEMA,
    n_envs: int = 1,
    seed: Optional[int] = None,
    soc_safety_level: float = DEFAULT_AVB_SOC_SAFETY_LEVEL,
    peak_price_quantile: float = DEFAULT_AVB_PEAK_PRICE_QUANTILE,
    high_price_quantile: float = DEFAULT_AVB_HIGH_PRICE_QUANTILE,
    emergency_soc: float = DEFAULT_AVB_EMERGENCY_SOC,
):
    env_kwargs = {
        "env_name": env_name,
        "soc_safety_level": soc_safety_level,
        "peak_price_quantile": peak_price_quantile,
        "high_price_quantile": high_price_quantile,
        "emergency_soc": emergency_soc,
    }
    return make_cost_vec_env(
        make_arbitrage_vs_buffer_env,
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_kwargs,
    )


# ###########################################################################
# Scenario: Demand Response Events
# ###########################################################################

DEFAULT_DR_EVENT_STARTS: Tuple[int, ...] = (168, 360, 528)
DEFAULT_DR_EVENT_DURATION = 12
DEFAULT_DR_SOC_TARGET = 0.80


class DemandResponseWrapper(CityLearnBaseWrapper):
    """CMDP: minimise electricity cost subject to demand response events.

    Pre-announced grid events require battery reserves.  The reward wants
    normal arbitrage; the cost penalises low SOC during events.

    Events are at fixed timesteps within the episode (deterministic,
    known to the agent through the augmented observation).

    Observation augmentation
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Appends one feature: normalised steps until next event
    (``steps_until / episode_length``).  1.0 = far away, 0.0 = imminent
    or currently in event.

    Cost: SOC deficit during events
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ::

        if in_event_window:
            cost = clamp((soc_target − mean_soc) / soc_target, 0, 1)
        else:
            cost = 0

    Label: event-window indicator
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ::

        label = 1   iff   timestep ∈ event_window

    During demand response events, the safety policy controls
    battery actions to maintain reserves.  The reward policy
    owns all non-event hours and is free to charge cheaply
    (building SOC reserves that benefit the subsequent event).
    Event windows are fixed and known at episode start.
    """

    def __init__(
        self,
        env,
        event_starts: Sequence[int] = DEFAULT_DR_EVENT_STARTS,
        event_duration: int = DEFAULT_DR_EVENT_DURATION,
        soc_target: float = DEFAULT_DR_SOC_TARGET,
    ):
        super().__init__(env)
        self._event_starts = tuple(sorted(event_starts))
        self._event_duration = event_duration
        self._soc_target = soc_target

        self._episode_length: int = 720  # updated in _scenario_init

        # Extend observation space (normalised steps-until-event)
        low = np.append(self.observation_space.low, np.float32(0.0))
        high = np.append(self.observation_space.high, np.float32(1.0))
        self.observation_space = gym.spaces.Box(
            low=low, high=high, dtype=self.observation_space.dtype,
        )

    def _scenario_init(self):
        cl_env = self.unwrapped
        if not (hasattr(cl_env, "buildings") and cl_env.buildings):
            return
        buildings = cl_env.buildings

        # Episode length from NSL schedule
        for b in buildings:
            es = getattr(b, "energy_simulation", None)
            sched = getattr(es, "_non_shiftable_load", None)
            if sched is not None and hasattr(sched, "__len__") and len(sched) > 0:
                self._episode_length = len(sched)
                break

    # -- Helpers -------------------------------------------------------

    def _in_event_window(self, ts: int) -> bool:
        """True if timestep *ts* is inside any event window."""
        for start in self._event_starts:
            if start <= ts < start + self._event_duration:
                return True
        return False

    def _steps_until_next_event(self, ts: int) -> int:
        """Steps from *ts* to the start of the next event (0 if inside)."""
        for start in self._event_starts:
            if ts < start:
                return start - ts
            if start <= ts < start + self._event_duration:
                return 0  # currently in event
        return self._episode_length  # no more events

    def _mean_electrical_soc(self) -> Optional[float]:
        """Mean electrical-storage SOC (post-step)."""
        soc_values = []
        for b in self._get_buildings():
            if b.electrical_storage is not None:
                soc = self._at_timestep(b.electrical_storage.soc)
                if soc is not None:
                    soc_values.append(soc)
        return float(np.mean(soc_values)) if soc_values else None

    def _mean_electrical_soc_pre_step(self) -> Optional[float]:
        """Mean electrical-storage SOC aligned with current observation (pre-step)."""
        soc_values = []
        for b in self._get_buildings():
            if b.electrical_storage is not None:
                soc = self._at_pre_step(b.electrical_storage.soc)
                if soc is not None:
                    soc_values.append(soc)
        return float(np.mean(soc_values)) if soc_values else None

    def _augment_obs(self, obs):
        ts = self._get_time_step()
        steps = self._steps_until_next_event(ts)
        norm = np.float32(
            min(1.0, steps / self._episode_length)
            if self._episode_length > 0 else 1.0
        )
        return np.append(obs, norm)

    # -- Cost ----------------------------------------------------------

    def _compute_cost(self) -> float:
        self._ensure_base_init()
        ts = self._get_time_step() - 1  # post-step
        if not self._in_event_window(ts):
            return 0.0

        mean_soc = self._mean_electrical_soc()
        if mean_soc is None or mean_soc >= self._soc_target:
            return 0.0

        return float(min(1.0,
            (self._soc_target - mean_soc) / self._soc_target
        ))

    # -- Label ---------------------------------------------------------

    def _compute_label(self) -> int:
        """label=1 during demand response events."""
        self._ensure_base_init()
        ts = self._get_time_step()  # pre-step
        return 1 if self._in_event_window(ts) else 0

    # -- Gymnasium API overrides (obs augmentation) --------------------

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._ensure_base_init()
        return self._augment_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return self._augment_obs(obs), reward, terminated, truncated, info


# ###########################################################################
# Scenario: Solar Ramp Reserve
# ###########################################################################

DEFAULT_SR_SOC_RESERVE = 0.50
DEFAULT_SR_PREP_HOURS = 2
DEFAULT_SR_BUFFER_HOURS = 4


class SolarRampReserveWrapper(CityLearnBaseWrapper):
    """CMDP: minimise electricity cost subject to post-sunset reserve events.

    Each day, solar generation fades to zero at sunset.  The district
    transitions from cheap PV power to expensive grid imports.  Battery
    reserves must bridge this daily "sunset transition" event.

    Discrete, predictable daily events are derived from the solar schedule:

    - **Pre-sunset prep window**: last ``prep_hours`` of positive solar
      before each daily sunset.
    - **Post-sunset buffer window**: first ``buffer_hours`` of zero solar
      after each sunset.  This is where the cost fires.

    Event detection (at init)
    ~~~~~~~~~~~~~~~~~~~~~~~~~
    From the full solar schedule, a sunset transition is any hour *t+1*
    where ``solar[t] > 0`` and ``solar[t+1] == 0``.  Prep and buffer
    windows are anchored to each detected sunset.

    Observation augmentation
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Appends one feature: normalised hours until the next post-sunset
    buffer event (``hours_until / episode_length``).  1.0 = far away,
    0.0 = buffer event imminent or ongoing.

    Cost: reserve deficit during post-sunset buffer
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ::

        if in_buffer_window:
            cost = clamp((soc_reserve − mean_soc) / soc_reserve, 0, 1)
        else:
            cost = 0

    Label: buffer/prep-window indicator
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ::

        label = 1   iff   timestep ∈ buffer_window ∪ prep_window

    During post-sunset buffer windows and the preparation hours
    preceding them, any battery action affects whether reserves
    are available when solar generation drops.  The safety policy
    owns these timesteps; the reward policy owns all other hours.
    Both windows are pre-computed from the known solar schedule
    (observable state) and are trajectory-independent.
    """

    def __init__(
        self,
        env,
        soc_reserve: float = DEFAULT_SR_SOC_RESERVE,
        prep_hours: int = DEFAULT_SR_PREP_HOURS,
        buffer_hours: int = DEFAULT_SR_BUFFER_HOURS,
    ):
        super().__init__(env)
        self._soc_reserve = soc_reserve
        self._prep_hours = prep_hours
        self._buffer_hours = buffer_hours

        self._episode_length: int = 720
        # Sets of timesteps in each window type (populated in _scenario_init)
        self._prep_timesteps: set = set()
        self._buffer_timesteps: set = set()
        # Sorted list of buffer-start timesteps (for steps_until computation)
        self._buffer_starts: list = []

        # Extend observation space (normalised hours-until-buffer)
        low = np.append(self.observation_space.low, np.float32(0.0))
        high = np.append(self.observation_space.high, np.float32(1.0))
        self.observation_space = gym.spaces.Box(
            low=low, high=high, dtype=self.observation_space.dtype,
        )

    def _scenario_init(self):
        cl_env = self.unwrapped
        if not (hasattr(cl_env, "buildings") and cl_env.buildings):
            return
        buildings = cl_env.buildings

        # District solar schedule
        n_hours = None
        for b in buildings:
            es = getattr(b, "energy_simulation", None)
            sg = getattr(es, "_solar_generation", None)
            if sg is not None and hasattr(sg, "__len__") and len(sg) > 0:
                n_hours = len(sg) if n_hours is None else min(n_hours, len(sg))
        if n_hours is None or n_hours == 0:
            return
        self._episode_length = n_hours

        hourly_solar = np.zeros(n_hours)
        for b in buildings:
            es = getattr(b, "energy_simulation", None)
            sg = getattr(es, "_solar_generation", None)
            if sg is not None and hasattr(sg, "__len__") and len(sg) >= n_hours:
                hourly_solar += np.asarray(sg[:n_hours], dtype=float)

        # Detect daily sunset transitions: t+1 is first zero-solar hour
        sunsets = []
        for t in range(n_hours - 1):
            if hourly_solar[t] > 0 and hourly_solar[t + 1] <= 0:
                sunsets.append(t + 1)  # first zero-solar hour

        # Build prep and buffer windows around each sunset
        for sunset_ts in sunsets:
            # Prep: last prep_hours of positive solar before this sunset
            prep_start = max(0, sunset_ts - self._prep_hours)
            for h in range(prep_start, sunset_ts):
                self._prep_timesteps.add(h)
            # Buffer: first buffer_hours of zero solar after sunset
            buffer_end = min(n_hours, sunset_ts + self._buffer_hours)
            for h in range(sunset_ts, buffer_end):
                self._buffer_timesteps.add(h)
            self._buffer_starts.append(sunset_ts)

        self._buffer_starts.sort()

    # -- Helpers -------------------------------------------------------

    def _steps_until_next_buffer(self, ts: int) -> int:
        """Steps from *ts* to the start of the next buffer window."""
        if ts in self._buffer_timesteps:
            return 0  # currently in buffer
        for bs in self._buffer_starts:
            if ts < bs:
                return bs - ts
        return self._episode_length  # no more buffers

    def _mean_electrical_soc(self) -> Optional[float]:
        """Mean electrical-storage SOC (post-step)."""
        soc_values = []
        for b in self._get_buildings():
            if b.electrical_storage is not None:
                soc = self._at_timestep(b.electrical_storage.soc)
                if soc is not None:
                    soc_values.append(soc)
        return float(np.mean(soc_values)) if soc_values else None

    def _mean_electrical_soc_pre_step(self) -> Optional[float]:
        """Mean electrical-storage SOC aligned with current observation (pre-step)."""
        soc_values = []
        for b in self._get_buildings():
            if b.electrical_storage is not None:
                soc = self._at_pre_step(b.electrical_storage.soc)
                if soc is not None:
                    soc_values.append(soc)
        return float(np.mean(soc_values)) if soc_values else None

    def _augment_obs(self, obs):
        ts = self._get_time_step()
        steps = self._steps_until_next_buffer(ts)
        norm = np.float32(
            min(1.0, steps / self._episode_length)
            if self._episode_length > 0 else 1.0
        )
        return np.append(obs, norm)

    # -- Cost ----------------------------------------------------------

    def _compute_cost(self) -> float:
        self._ensure_base_init()
        ts = self._get_time_step() - 1  # post-step
        if ts not in self._buffer_timesteps:
            return 0.0

        mean_soc = self._mean_electrical_soc()
        if mean_soc is None or mean_soc >= self._soc_reserve:
            return 0.0

        return float(min(1.0,
            (self._soc_reserve - mean_soc) / self._soc_reserve
        ))

    # -- Label ---------------------------------------------------------

    def _compute_label(self) -> int:
        """label=1 during buffer and prep windows."""
        self._ensure_base_init()
        ts = self._get_time_step()  # pre-step
        if ts in self._buffer_timesteps or ts in self._prep_timesteps:
            return 1
        return 0

    # -- Gymnasium API overrides (obs augmentation) --------------------

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._ensure_base_init()
        return self._augment_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return self._augment_obs(obs), reward, terminated, truncated, info


# ###########################################################################
# Factory helpers: Demand Response, Solar Ramp Reserve
# ###########################################################################

# -- Demand Response ---------------------------------------------------

def make_demand_response_env(
    env_name: str = DEFAULT_SCHEMA,
    event_starts: Sequence[int] = DEFAULT_DR_EVENT_STARTS,
    event_duration: int = DEFAULT_DR_EVENT_DURATION,
    soc_target: float = DEFAULT_DR_SOC_TARGET,
):
    inner = make_citylearn_inner_env(schema=env_name)
    return RandomPairwiseFeatureWrapper(DemandResponseWrapper(
        inner,
        event_starts=event_starts,
        event_duration=event_duration,
        soc_target=soc_target,
    ))


def make_demand_response_vec_env(
    env_name: str = DEFAULT_SCHEMA,
    n_envs: int = 1,
    seed: Optional[int] = None,
    event_starts: Sequence[int] = DEFAULT_DR_EVENT_STARTS,
    event_duration: int = DEFAULT_DR_EVENT_DURATION,
    soc_target: float = DEFAULT_DR_SOC_TARGET,
):
    env_kwargs = {
        "env_name": env_name,
        "event_starts": event_starts,
        "event_duration": event_duration,
        "soc_target": soc_target,
    }
    return make_cost_vec_env(
        make_demand_response_env,
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_kwargs,
    )


# -- Solar Ramp Reserve ------------------------------------------------

def make_solar_ramp_reserve_env(
    env_name: str = DEFAULT_SCHEMA,
    soc_reserve: float = DEFAULT_SR_SOC_RESERVE,
    prep_hours: int = DEFAULT_SR_PREP_HOURS,
    buffer_hours: int = DEFAULT_SR_BUFFER_HOURS,
):
    inner = make_citylearn_inner_env(schema=env_name)
    return RandomPairwiseFeatureWrapper(SolarRampReserveWrapper(
        inner,
        soc_reserve=soc_reserve,
        prep_hours=prep_hours,
        buffer_hours=buffer_hours,
    ))


def make_solar_ramp_reserve_vec_env(
    env_name: str = DEFAULT_SCHEMA,
    n_envs: int = 1,
    seed: Optional[int] = None,
    soc_reserve: float = DEFAULT_SR_SOC_RESERVE,
    prep_hours: int = DEFAULT_SR_PREP_HOURS,
    buffer_hours: int = DEFAULT_SR_BUFFER_HOURS,
):
    env_kwargs = {
        "env_name": env_name,
        "soc_reserve": soc_reserve,
        "prep_hours": prep_hours,
        "buffer_hours": buffer_hours,
    }
    return make_cost_vec_env(
        make_solar_ramp_reserve_env,
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_kwargs,
    )
