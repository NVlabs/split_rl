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

"""
Wrappers around SUMO-RL for use with SB3 via shared-policy parameter sharing.

SUMO-RL exposes a PettingZoo ParallelEnv where each traffic signal is an agent
with its own observation/action space. For shared-policy training (single SB3
policy controlling all agents), we convert to a VecEnv where each agent is a
separate "environment slot" for shared-policy parameter sharing.

Pipeline:  sumo_rl.parallel_env(...)
        → SumoRewardCostWrapper  (reward/cost split via native SUMO events)
        → SuperSuit pettingzoo_env_to_vec_env_v1 + concat_vec_envs_v1
        → VecCostMonitor
        → SB3 VecEnv

Observations: [phase_one_hot, min_green, lane_densities, lane_queues]
  - Dimension varies per intersection topology (different #lanes).
  - For shared policy, all intersections must have the SAME obs/action dims.
    SUMO-RL RESCO benchmarks satisfy this for grid networks (grid4x4, arterial4x4).
Actions: Discrete(n_phases), select next green phase.
Rewards: per-agent scalar, pressure.
Cost:    priority-event violation (bus_priority, convoy_priority or premium_priority).
Label:   per-scenario ownership rule computed by the wrapper.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import gymnasium as gym
import numpy as np
from pettingzoo import ParallelEnv
from stable_baselines3.common.vec_env import VecMonitor

import supersuit as ss


# Cost function registry

COST_FN_REGISTRY: Dict[str, str] = {
    "bus_priority": "Per-agent: 1 if any bus local wait >= T_cost, binary violation, label fires at T_warn (anticipatory), fixed-corridor injection, obs-extended",
    "convoy_priority": "Per-agent: 1 if convoy is actively being split (0 < progress < 1) on unserved lane, binary violation, label fires when the convoy becomes visible (anticipatory), obs-extended",
    "premium_priority": "Per-agent: 1 if premium vehicle local delay >= T_cost, binary violation, route-level delay tracking, label fires at T_warn (anticipatory), obs-extended",
}


# PettingZoo wrapper: reward/cost split with configurable cost functions

class SumoRewardCostWrapper(ParallelEnv):
    """
    PettingZoo ParallelEnv wrapper around sumo_rl.parallel_env that:

      reward = pressure: the primary objective
      info['cost']            = binary constraint violation cost (0/1)
      info['original_reward'] = unmodified sumo-rl reward
      info['safety_label']    = label: 0 (reward objective), 1 (cost objective).

    Scenarios (exogenous event injection):
      - "premium_priority": binary cost when premium vehicle delay exceeds T_cost.
      - "convoy_priority":  binary cost when convoy is actively split.
      - "bus_priority":     binary cost when bus waits past T_cost.

    Labels are ownership rules that partition the state space. The cost
    objective owns (label=1) when a bus or premium vehicle is past its
    warning threshold, when a premium vehicle waits on a red lane and the
    controller can act, or when a convoy is visible on an incoming lane.

    Event generation is exogenous: static conflict routes precomputed at
    reset from network topology (side-street approaches), selected via
    persistent episode RNG. All methods see identical event distributions.

    Parameters
    ----------
    env : ParallelEnv
        PettingZoo parallel env from sumo_rl.parallel_env().
    cost_fn : str
        Cost function to use. See COST_FN_REGISTRY.
    """

    def __init__(
        self,
        env: ParallelEnv,
        cost_fn: str = "convoy_priority",
        # Bus / convoy injection parameters
        bus_injection_interval: float = 30.0,
        bus_count_per_injection: int = 1,
        bus_cost_threshold: float = 15.0,
        bus_warn_threshold: float = 6.0,
        convoy_injection_interval: float = 80.0,
        convoy_size_min: int = 10,
        convoy_size_max: int = 12,
        convoy_headway: float = 2.0,
        # Premium vehicle injection parameters
        premium_injection_interval: float = 15.0,
        premium_cost_threshold: float = 8.0,
        premium_warn_threshold: float = 3.0,
        premium_count_per_injection: int = 1,
        premium_headway: float = 2.0,
        # Scenario event probability (0.0 = events every episode, 0.25 = 25% clean)
        clean_episode_prob: float = 0.5,
    ):
        if cost_fn not in COST_FN_REGISTRY:
            raise ValueError(
                f"Unknown cost_fn '{cost_fn}'. Available: {list(COST_FN_REGISTRY.keys())}"
            )
        self._env = env
        self.possible_agents = env.possible_agents
        self.agents = list(env.possible_agents)
        self.metadata = getattr(env, "metadata", {})
        self.render_mode = getattr(env, "render_mode", None)

        self._cost_fn = cost_fn

        # Bus / convoy / premium injection parameters
        self._bus_injection_interval = bus_injection_interval
        self._bus_count_per_injection = bus_count_per_injection
        self._bus_cost_threshold = bus_cost_threshold    # T_bus
        self._bus_warn_threshold = bus_warn_threshold    # T_warn
        self._convoy_injection_interval = convoy_injection_interval
        self._convoy_size_min = convoy_size_min
        self._convoy_size_max = convoy_size_max
        self._convoy_headway = convoy_headway

        # Premium vehicle injection parameters
        self._premium_injection_interval = premium_injection_interval
        self._premium_cost_threshold = premium_cost_threshold   # T_premium
        self._premium_warn_threshold = premium_warn_threshold   # T_warn_premium
        self._premium_count_per_injection = premium_count_per_injection
        self._premium_headway = premium_headway

        # Clean episode probability (shared across all event-based scenarios)
        self._clean_episode_prob = clean_episode_prob
        self._is_clean_episode = False  # set at each reset()
        # Persistent episode-level RNG for all scenario randomness.
        # Created fresh each reset() from the episode seed.
        self._scenario_rng: Optional[np.random.RandomState] = None
        self._episode_count: int = 0

        # Precomputed conflict-route pool (built at reset from network metadata)
        self._conflict_routes: List[List[str]] = []
        self._bus_routes: List[List[str]] = []     # deterministic side-direction routes for buses
        self._bus_route_cursor: int = 0            # round-robin index into _bus_routes

        # Bus / convoy runtime state (populated in reset)
        self._next_bus_time: float = 0.0           # sim-time for next bus injection
        self._next_convoy_time: float = 0.0        # sim-time for next convoy injection
        self._next_premium_time: float = 0.0       # sim-time for next premium injection
        self._bus_vtype_created: bool = False
        self._convoy_vtype_created: bool = False
        self._premium_vtype_created: bool = False
        self._bus_counter: int = 0
        self._convoy_counter: int = 0
        self._premium_counter: int = 0
        # Live sets of injected special vehicle IDs (for fast detection)
        self._active_bus_ids: Set[str] = set()
        self._active_premium_ids: Set[str] = set()
        # Per-agent per-lane bus/convoy/premium features (updated each step)
        self._has_bus: Dict[str, np.ndarray] = {}
        self._bus_wait: Dict[str, np.ndarray] = {}
        self._bus_count: Dict[str, np.ndarray] = {}  # number of buses per lane
        self._has_convoy: Dict[str, np.ndarray] = {}
        self._convoy_count: Dict[str, np.ndarray] = {}  # raw visible count per lane
        self._convoy_seen_frac: Dict[str, np.ndarray] = {}  # seen/total_size per lane (obs-exposed)
        self._convoy_progress: Dict[str, np.ndarray] = {}  # fraction of convoy past stop line
        # Track which convoy IDs belong to which platoon for split detection
        self._active_convoys: Dict[int, List[str]] = {}  # convoy_id → [veh_id, ...]
        self._convoy_info: Dict[int, dict] = {}  # convoy_id → {total_size, vids}
        # Per-agent tracking: which convoy vehicle IDs have ever been seen
        # on this agent's incoming lanes.  Used for correct per-intersection
        # progress: progress = (ever_seen − still_on_incoming) / ever_seen
        self._convoy_seen_by_agent: Dict[str, Dict[int, Set[str]]] = {}  # agent → convoy_id → {vid, …}
        # Premium vehicle features
        self._has_premium: Dict[str, np.ndarray] = {}
        self._premium_wait: Dict[str, np.ndarray] = {}
        # Route-level tracking: vid → {depart_time, route_edges, prefix_times, edge_to_idx}
        # prefix_times[i] is the free-flow travel time to the start of edge i
        self._premium_vehicle_info: Dict[str, Dict] = {}
        # Per-agent entry-delay: snapshot route_delay when vehicle first appears
        # at this agent's lanes. local_delay = route_delay - entry_delay.
        self._premium_entry_delay: Dict[str, Dict[str, float]] = {}  # agent → {vid → entry_delay}

        # Per-agent side-street lane indices (into ts.lanes)
        # Populated in reset() via _classify_mainline_side()
        self._side_lane_indices: Dict[str, List[int]] = {}

        # Phase → served lane indices mapping (populated in reset)
        # phase_to_lanes[agent_id][green_phase_idx] = [lane_idx, ...]
        self._phase_to_lanes: Dict[str, Dict[int, List[int]]] = {}

        # Cache original observation/action spaces
        raw_obs_spaces = {
            agent: env.observation_space(agent) for agent in self.possible_agents
        }
        raw_action_spaces = {
            agent: env.action_space(agent) for agent in self.possible_agents
        }

        # Heterogeneous phase counts: expose max_n_actions, clip invalid actions.
        action_dims = [raw_action_spaces[a].n for a in self.possible_agents]
        self._max_n_actions = max(action_dims)
        self._agent_n_actions = {a: raw_action_spaces[a].n for a in self.possible_agents}
        self._heterogeneous_actions = not all(d == self._max_n_actions for d in action_dims)

        if self._heterogeneous_actions:
            import warnings
            warnings.warn(
                f"Heterogeneous action spaces detected "
                f"(min={min(action_dims)}, max={max(action_dims)}). "
                f"Out-of-range actions will be clipped to action 0. "
                f"For clean benchmarks, use networks with uniform phase counts.",
                stacklevel=2,
            )

        self.action_spaces = {
            agent: gym.spaces.Discrete(self._max_n_actions)
            for agent in self.possible_agents
        }

        # Pad observation spaces to max dim for networks with non-uniform
        # intersection topologies (different #lanes → different obs dims).
        obs_dims = [raw_obs_spaces[a].shape[0] for a in self.possible_agents]
        self._max_obs_dim = max(obs_dims)
        self._needs_obs_padding = not all(d == self._max_obs_dim for d in obs_dims)

        # Bus/convoy obs extension: compute max_n_lanes from obs layout
        # obs = [phase_one_hot(n_phases), min_green(1), density(n_lanes), queue(n_lanes)]
        # n_lanes = (obs_dim - n_phases_for_that_agent - 1) / 2
        # Use max_n_lanes across ALL agents for uniform obs extension size.
        self._obs_extension_dim = 0
        self._raw_max_obs_dim = self._max_obs_dim  # pre-extension dim for padding
        if self._cost_fn in ("bus_priority", "convoy_priority", "premium_priority"):
            max_n_lanes = max(
                (raw_obs_spaces[a].shape[0] - self._agent_n_actions[a] - 1) // 2
                for a in self.possible_agents
            )
            self._ext_max_n_lanes = max_n_lanes
            if self._cost_fn == "bus_priority":
                self._obs_extension_dim = 3 * max_n_lanes  # has_bus + bus_count + bus_wait
            elif self._cost_fn == "convoy_priority":
                self._obs_extension_dim = 3 * max_n_lanes  # has_convoy + convoy_seen_frac + convoy_progress
            elif self._cost_fn == "premium_priority":
                self._obs_extension_dim = 2 * max_n_lanes  # has_premium + premium_wait
            self._max_obs_dim += self._obs_extension_dim

        if self._needs_obs_padding or self._obs_extension_dim > 0:
            padded_space = gym.spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self._max_obs_dim,), dtype=np.float32,
            )
            self.observation_spaces = {a: padded_space for a in self.possible_agents}
        else:
            self.observation_spaces = raw_obs_spaces

        # Per-step TraCI query cache: avoids redundant IPC for the same
        # agent+method across cost / label / metrics within one step.
        # Cleared at top of _process_step(); keyed by (agent_id, method_name).
        self._step_cache: Dict[tuple, Any] = {}

        # TraCI connection (set after first reset)
        self._sumo = None
        self._sumo_env = None  # underlying SumoEnvironment

        # Episode accumulators
        self._episode_costs: Dict = {}
        self._episode_original_rewards: Dict = {}
        self._episode_max_queued: Dict[str, int] = {}
        self._episode_max_wait: Dict[str, float] = {}

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _transform_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Zero-pad observations for non-uniform networks.

        Pads to self._raw_max_obs_dim (pre-extension). Bus/convoy
        features are appended separately by _extend_obs().
        """
        if not self._needs_obs_padding:
            return obs
        padded = {}
        for agent, ob in obs.items():
            ob = np.asarray(ob, dtype=np.float32)
            if ob.shape[0] < self._raw_max_obs_dim:
                ob = np.pad(ob, (0, self._raw_max_obs_dim - ob.shape[0]))
            padded[agent] = ob
        return padded

    def _get_sumo_env(self):
        """Get the underlying SumoEnvironment instance."""
        if self._sumo_env is None:
            env = self._env.unwrapped
            if hasattr(env, "env"):
                env = env.env
            self._sumo_env = env
        return self._sumo_env

    def _get_traci(self):
        """Get TraCI connection from the underlying SumoEnvironment."""
        if self._sumo is None:
            sumo_env = self._get_sumo_env()
            self._sumo = getattr(sumo_env, "sumo", None)
        return self._sumo

    def _get_traffic_signal(self, agent_id: str):
        """Get the TrafficSignal object for a specific agent."""
        sumo_env = self._get_sumo_env()
        if sumo_env is not None and hasattr(sumo_env, 'traffic_signals'):
            return sumo_env.traffic_signals.get(agent_id)
        return None

    def _ts_query(self, agent_id: str, method_name: str):
        """Cached TrafficSignal query: avoids redundant TraCI calls within one step.

        Each (agent_id, method_name) pair is queried at most once per
        env step.  Cache is cleared at the start of _process_step().
        """
        key = (agent_id, method_name)
        result = self._step_cache.get(key)
        if result is not None:
            return result
        ts = self._get_traffic_signal(agent_id)
        if ts is None:
            return None
        result = getattr(ts, method_name)()
        self._step_cache[key] = result
        return result

    # Lane direction classification

    def _classify_mainline_side(self):
        """Classify lanes as mainline vs side-street per agent.

        The direction with more incoming lanes is mainline (EW wins ties).

        Also builds the phase→served-lanes mapping used by the cost and
        label functions ("is this lane currently served?").
        """
        sumo = self._get_traci()
        if sumo is None:
            return

        self._side_lane_indices.clear()
        self._phase_to_lanes.clear()

        for agent_id in self.possible_agents:
            ts = self._get_traffic_signal(agent_id)
            if ts is None:
                continue

            agent_pos = sumo.junction.getPosition(agent_id)

            # Classify each lane as NS or EW
            ns_idx = []
            ew_idx = []
            for i, lane in enumerate(ts.lanes):
                edge = '_'.join(lane.split('_')[:-1])
                src_node = sumo.edge.getFromJunction(edge)
                src_pos = sumo.junction.getPosition(src_node)
                dx = src_pos[0] - agent_pos[0]
                dy = src_pos[1] - agent_pos[1]
                if abs(dy) >= abs(dx):
                    ns_idx.append(i)
                else:
                    ew_idx.append(i)

            # Direction with more lanes is mainline (EW wins ties)
            if len(ew_idx) >= len(ns_idx):
                self._side_lane_indices[agent_id] = ns_idx
            else:
                self._side_lane_indices[agent_id] = ew_idx

            # Build phase → served lane indices mapping
            connections = sumo.trafficlight.getControlledLinks(agent_id)
            logic = sumo.trafficlight.getAllProgramLogics(agent_id)[0]
            phase_map = {}
            green_idx = 0
            for phase in logic.phases:
                if 'G' not in phase.state and 'g' not in phase.state:
                    continue
                served = set()
                for ci, c in enumerate(phase.state):
                    if c in ('G', 'g') and ci < len(connections):
                        for (in_lane, _, _) in connections[ci]:
                            if in_lane in ts.lanes:
                                served.add(ts.lanes.index(in_lane))
                phase_map[green_idx] = sorted(served)
                green_idx += 1
            self._phase_to_lanes[agent_id] = phase_map

    # Bus / Convoy vehicle injection

    def _discover_boundary_edges(self):
        """Find edges connected to boundary (dead-end) nodes for route generation.

        Boundary nodes are those with only one connected edge, the entry/exit
        points of the network. We collect edges that START at boundary nodes
        (suitable as route origins) and edges that END at boundary nodes
        (suitable as route destinations).
        """
        sumo = self._get_traci()
        if sumo is None:
            return

        all_edges = sumo.edge.getIDList()
        # Filter out internal edges (start with ':')
        normal_edges = [e for e in all_edges if not e.startswith(':')]

        # Count edge connections per node
        from collections import Counter
        node_edge_count = Counter()
        for e in normal_edges:
            node_edge_count[sumo.edge.getFromJunction(e)] += 1
            node_edge_count[sumo.edge.getToJunction(e)] += 1

        # Boundary nodes: those with few connections (typically 1-2)
        # For grid/arterial networks, boundary nodes have exactly 1 edge
        # Use threshold of 2 to also catch corner nodes
        boundary_nodes = {n for n, c in node_edge_count.items() if c <= 2}

        # Collect edges starting from boundary nodes (for origins)
        self._origin_edges = [e for e in normal_edges
                              if sumo.edge.getFromJunction(e) in boundary_nodes]
        # Collect edges ending at boundary nodes (for destinations)
        self._dest_edges = [e for e in normal_edges
                            if sumo.edge.getToJunction(e) in boundary_nodes]

        # Fallback: if we didn't find enough, use all normal edges
        if len(self._origin_edges) < 2:
            self._origin_edges = normal_edges
        if len(self._dest_edges) < 2:
            self._dest_edges = normal_edges

    def _select_random_route(self, rng) -> Optional[List[str]]:
        """Pick a random valid route through the network.

        Fallback when no conflict routes are available.  Exogenous: uses
        ONLY network structure + RNG seed, not the agent's current phase
        or queue state.

        Returns a list of edge IDs forming a valid SUMO route, or
        None if no route can be found.
        """
        sumo = self._get_traci()
        if sumo is None:
            return None

        origins = list(self._origin_edges)
        dests = list(self._dest_edges)
        rng.shuffle(origins)
        rng.shuffle(dests)

        import os as _os
        _stderr_fd = _os.dup(2)
        try:
            _devnull = _os.open(_os.devnull, _os.O_WRONLY)
            _os.dup2(_devnull, 2)
            _os.close(_devnull)
            _suppress = True
        except OSError:
            _suppress = False

        result = None
        for origin in origins[:8]:
            for dest in dests[:8]:
                if origin == dest:
                    continue
                try:
                    stage = sumo.simulation.findRoute(origin, dest)
                    if hasattr(stage, 'edges') and len(stage.edges) >= 2:
                        result = list(stage.edges)
                        break
                except Exception:
                    continue
            if result is not None:
                break

        if _suppress:
            _os.dup2(_stderr_fd, 2)
        _os.close(_stderr_fd)
        return result

    def _precompute_conflict_routes(self):
        """Build a pool of routes through side-street approaches.

        Computed once at reset from static network metadata:
        - _classify_mainline_side() → side-street lane indices per agent
        - Side-street lanes → incoming side-street edges
        - Enumerate boundary→boundary routes via findRoute
        - Keep routes with highest side-street edge fraction

        These routes force special vehicles through minority approaches,
        creating structural conflict with the pressure reward (which
        optimises mainline throughput).  The routes are:
        - Static: determined by network topology, not live state
        - Exogenous: no dependence on current policy / queues / phases
        - Conflict-inducing: side-street traversal opposes pressure
        """
        sumo = self._get_traci()
        if sumo is None:
            self._conflict_routes = []
            return

        # Collect all side-street incoming-edge IDs across intersections
        side_edges = set()
        for agent_id in self.possible_agents:
            ts = self._get_traffic_signal(agent_id)
            if ts is None:
                continue
            for i in self._side_lane_indices.get(agent_id, []):
                if i < len(ts.lanes):
                    edge = '_'.join(ts.lanes[i].split('_')[:-1])
                    side_edges.add(edge)

        if not side_edges:
            self._conflict_routes = []
            return

        # Enumerate candidate routes, score by side-edge fraction.
        # Suppress stderr during findRoute: SUMO C++ prints "No connection"
        # warnings for unreachable pairs, which we handle gracefully.
        import os as _os
        _stderr_fd = _os.dup(2)
        try:
            _devnull = _os.open(_os.devnull, _os.O_WRONLY)
            _os.dup2(_devnull, 2)
            _os.close(_devnull)
            _suppress = True
        except OSError:
            _suppress = False

        candidates = []
        seen = set()
        for origin in self._origin_edges:
            for dest in self._dest_edges:
                if origin == dest:
                    continue
                try:
                    stage = sumo.simulation.findRoute(origin, dest)
                    if not hasattr(stage, 'edges') or len(stage.edges) < 2:
                        continue
                    route = tuple(stage.edges)
                    if route in seen:
                        continue
                    seen.add(route)
                    n_side = len(side_edges.intersection(route))
                    if n_side > 0:
                        score = n_side / len(route)
                        candidates.append((score, list(route)))
                except Exception:
                    continue

        # Restore stderr
        if _suppress:
            _os.dup2(_stderr_fd, 2)
        _os.close(_stderr_fd)

        # Sort by side-edge fraction (descending), keep top routes
        candidates.sort(key=lambda x: x[0], reverse=True)
        self._conflict_routes = [r for _, r in candidates[:50]]

    def _precompute_bus_routes(self):
        """Build a small fixed set of bus-corridor routes.

        Bus corridors are the top 4 conflict routes ranked by
        side-edge fraction.  These are used round-robin so that
        buses always arrive on the SAME designated lanes, a
        recurring structured service obligation.
        """
        if not self._conflict_routes:
            self._bus_routes = []
            return
        # Take top 4 routes with most side-street edges (already sorted)
        self._bus_routes = self._conflict_routes[:4]
        self._bus_route_cursor = 0

    def _select_bus_route(self) -> Optional[List[str]]:
        """Pick next bus corridor route (round-robin).

        Deterministic cycling through the fixed bus-corridor pool.
        Every bus uses the same small set of lanes.
        """
        if not self._bus_routes:
            return self._select_conflict_route()
        route = list(self._bus_routes[self._bus_route_cursor % len(self._bus_routes)])
        self._bus_route_cursor += 1
        return route

    def _precompute_premium_routes(self):
        """Build a small fixed set of premium-corridor routes.

        Premium corridors are conflict routes that are DIFFERENT from
        bus corridors, creating a distinct recurring obligation.  Uses
        up to 4 conflict routes not in the bus pool, falling back to the
        full conflict pool if fewer than 2 remain.  Round-robin injection
        keeps premium vehicles on the same designated lanes.
        """
        if not self._conflict_routes:
            self._premium_routes = []
            return
        # Use routes that are NOT in the bus pool to avoid overlap
        bus_set = {tuple(r) for r in getattr(self, '_bus_routes', [])}
        candidates = [r for r in self._conflict_routes if tuple(r) not in bus_set]
        if len(candidates) < 2:
            candidates = self._conflict_routes
        self._premium_routes = candidates[:4]
        self._premium_route_cursor = 0

    def _select_premium_route(self) -> Optional[List[str]]:
        """Pick next premium corridor route (round-robin).

        Deterministic cycling through fixed premium-corridor pool.
        Every premium vehicle uses the same small set of lanes.
        """
        if not self._premium_routes:
            return self._select_conflict_route()
        route = list(self._premium_routes[self._premium_route_cursor % len(self._premium_routes)])
        self._premium_route_cursor += 1
        return route

    def _select_conflict_route(self) -> Optional[List[str]]:
        """Pick a route from the precomputed conflict-route pool.

        Static and conflict-inducing: routes traverse side-street
        approaches.  Selection is exogenous (episode RNG).
        Falls back to random route if no conflict routes available.
        """
        if not self._conflict_routes:
            return self._select_random_route(self._scenario_rng)
        idx = self._scenario_rng.randint(0, len(self._conflict_routes))
        return list(self._conflict_routes[idx])

    def _create_bus_vtype(self):
        """Create a 'priority_bus' vehicle type via TraCI."""
        sumo = self._get_traci()
        if sumo is None or self._bus_vtype_created:
            return
        try:
            sumo.vehicletype.copy("DEFAULT_VEHTYPE", "priority_bus")
            sumo.vehicletype.setLength("priority_bus", 12.0)
            sumo.vehicletype.setMaxSpeed("priority_bus", 11.1)  # ~40 km/h
            sumo.vehicletype.setColor("priority_bus", (0, 128, 255, 255))  # blue
            sumo.vehicletype.setVehicleClass("priority_bus", "bus")
            self._bus_vtype_created = True
        except Exception:
            pass  # vtype might already exist from previous episode

    def _create_convoy_vtype(self):
        """Create a 'convoy_vehicle' vehicle type via TraCI.

        Convoy vehicles are regular-sized cars with a distinctive color.
        They drive at normal speed and queue normally at red lights.
        The constraint comes from the GROUP needing sustained green.
        """
        sumo = self._get_traci()
        if sumo is None or self._convoy_vtype_created:
            return
        try:
            sumo.vehicletype.copy("DEFAULT_VEHTYPE", "convoy_vehicle")
            sumo.vehicletype.setLength("convoy_vehicle", 5.0)
            sumo.vehicletype.setMaxSpeed("convoy_vehicle", 13.9)  # ~50 km/h
            sumo.vehicletype.setColor("convoy_vehicle", (0, 200, 0, 255))  # green
            self._convoy_vtype_created = True
        except Exception:
            pass

    def _create_premium_vtype(self):
        """Create a 'premium_vehicle' vehicle type via TraCI.

        Premium vehicles are ordinary cars; only the cost function treats
        them as high-priority.
        """
        sumo = self._get_traci()
        if sumo is None or self._premium_vtype_created:
            return
        try:
            sumo.vehicletype.copy("DEFAULT_VEHTYPE", "premium_vehicle")
            sumo.vehicletype.setLength("premium_vehicle", 5.0)
            sumo.vehicletype.setMaxSpeed("premium_vehicle", 13.9)  # same as default
            sumo.vehicletype.setColor("premium_vehicle", (255, 215, 0, 255))  # gold
            self._premium_vtype_created = True
        except Exception:
            pass

    def _inject_vehicles(self, sim_time: float):
        """Inject bus / convoy / premium vehicles based on current simulation time.

        Called each agent step (every delta_time seconds). Checks if it's
        time to inject a new bus, convoy, or premium vehicle and does so via TraCI.
        """
        sumo = self._get_traci()
        if sumo is None:
            return
        rng = self._scenario_rng

        # Bus injection: fixed corridor routes (round-robin)
        if self._cost_fn == "bus_priority" and sim_time >= self._next_bus_time:
            for _b in range(self._bus_count_per_injection):
                route_edges = self._select_bus_route()
                if route_edges is not None and len(route_edges) >= 2:
                    bus_id = f"bus_{self._bus_counter}"
                    route_id = f"bus_route_{self._bus_counter}"
                    try:
                        sumo.route.add(route_id, route_edges)
                        sumo.vehicle.add(bus_id, route_id, typeID="priority_bus")
                        self._active_bus_ids.add(bus_id)
                        self._bus_counter += 1
                    except Exception:
                        pass
            # Schedule next bus injection with some randomness
            self._next_bus_time = sim_time + self._bus_injection_interval * (0.8 + 0.4 * rng.random())

        # Convoy injection: static conflict route (side-street approach)
        if self._cost_fn == "convoy_priority" and sim_time >= self._next_convoy_time:
            route_edges = self._select_conflict_route()
            if route_edges is not None and len(route_edges) >= 2:
                platoon_size = rng.randint(self._convoy_size_min, self._convoy_size_max + 1)
                route_id = f"convoy_route_{self._convoy_counter}"
                convoy_id = self._convoy_counter
                try:
                    sumo.route.add(route_id, route_edges)
                except Exception:
                    platoon_size = 0  # route invalid, skip
                veh_ids = []
                for v in range(platoon_size):
                    vid = f"convoy_{convoy_id}_v{v}"
                    try:
                        depart = str(sim_time + v * self._convoy_headway)
                        sumo.vehicle.add(vid, route_id, typeID="convoy_vehicle",
                                         depart=depart)
                        veh_ids.append(vid)
                    except Exception:
                        pass
                if veh_ids:
                    self._active_convoys[convoy_id] = veh_ids
                    self._convoy_info[convoy_id] = {
                        "total_size": len(veh_ids),
                        "vids": set(veh_ids),
                    }
                self._convoy_counter += 1
            self._next_convoy_time = sim_time + self._convoy_injection_interval * (0.8 + 0.4 * rng.random())

        # Premium injection: single VIP on fixed corridor (round-robin)
        if self._cost_fn == "premium_priority" and sim_time >= self._next_premium_time:
            route_edges = self._select_premium_route()
            if route_edges is not None and len(route_edges) >= 2:
                route_id = f"premium_route_{self._premium_counter}"
                try:
                    sumo.route.add(route_id, route_edges)
                    # Precompute cumulative free-flow prefix times per edge
                    # prefix_times[i] = free-flow time to reach START of edge i
                    prefix_times = [0.0]
                    for edge_id in route_edges:
                        try:
                            e_len = sumo.lane.getLength(edge_id + "_0")
                            e_spd = sumo.lane.getMaxSpeed(edge_id + "_0")
                            prefix_times.append(prefix_times[-1] + e_len / max(e_spd, 1.0))
                        except Exception:
                            prefix_times.append(prefix_times[-1])
                    # Build edge→index lookup for fast position mapping
                    edge_to_idx = {e: i for i, e in enumerate(route_edges)}
                    for k in range(self._premium_count_per_injection):
                        prem_id = f"premium_{self._premium_counter}_{k}"
                        depart_t = sim_time + k * self._premium_headway
                        depart = str(depart_t)
                        sumo.vehicle.add(prem_id, route_id, typeID="premium_vehicle", depart=depart)
                        self._active_premium_ids.add(prem_id)
                        # Record route-level info for delay tracking
                        self._premium_vehicle_info[prem_id] = {
                            "depart_time": depart_t,
                            "route_edges": list(route_edges),
                            "prefix_times": prefix_times,
                            "edge_to_idx": edge_to_idx,
                        }
                    self._premium_counter += 1
                except Exception:
                    pass
            self._next_premium_time = sim_time + self._premium_injection_interval * (0.8 + 0.4 * rng.random())

    def _detect_special_vehicles(self):
        """Detect bus/convoy/premium vehicles on each agent's incoming lanes.

        Optimised: instead of scanning ALL vehicles on ALL lanes, we query
        only the known injected special vehicle IDs (tracked in
        _active_bus_ids, _active_convoys, _active_premium_ids) and look
        up their lane via a single TraCI call per vehicle.  This reduces
        TraCI calls from O(agents × lanes × vehicles) to O(special_vehicles).
        """
        sumo = self._get_traci()
        if sumo is None:
            return

        need_bus = self._cost_fn == "bus_priority"
        need_convoy = self._cost_fn == "convoy_priority"
        need_premium = self._cost_fn == "premium_priority"

        # Reset per-agent per-lane arrays (reuse existing allocations)
        for agent_id in self.possible_agents:
            if need_bus:
                self._has_bus[agent_id].fill(0)
                self._bus_wait[agent_id].fill(0)
                self._bus_count[agent_id].fill(0)
            if need_convoy:
                self._has_convoy[agent_id].fill(0)
                self._convoy_count[agent_id].fill(0)
                self._convoy_seen_frac[agent_id].fill(0)
                self._convoy_progress[agent_id].fill(0)
            if need_premium:
                self._has_premium[agent_id].fill(0)
                self._premium_wait[agent_id].fill(0)

        # Per-agent convoy tracking for this step
        # convoy_on_incoming[agent_id][convoy_id] = set of vids on incoming
        convoy_on_incoming: Dict[str, Dict[int, Set[str]]] = {} if need_convoy else {}
        convoy_lane_map: Dict[str, Dict[int, int]] = {} if need_convoy else {}  # agent → {cid → lane_idx}

        # Query only known special vehicles
        # Get the set of vehicles currently in the simulation ONCE to avoid
        # querying departed vehicles (which causes noisy libsumo stderr).
        live_vehicles = set(sumo.vehicle.getIDList())
        departed = set()

        if need_bus:
            for vid in list(self._active_bus_ids):
                if vid not in live_vehicles:
                    if vid in self._seen_bus_ids:
                        departed.add(vid)  # was in sim, now gone
                    continue
                self._seen_bus_ids.add(vid)
                lane = sumo.vehicle.getLaneID(vid)
                vwait = sumo.vehicle.getWaitingTime(vid)
                mapping = self._lane_to_agent.get(lane)
                if mapping is None:
                    continue
                agent_id, lane_idx = mapping
                self._has_bus[agent_id][lane_idx] = 1.0
                self._bus_count[agent_id][lane_idx] += 1.0
                self._bus_wait[agent_id][lane_idx] = max(
                    self._bus_wait[agent_id][lane_idx], vwait)
            self._active_bus_ids -= departed

        if need_convoy:
            all_convoy_vids = set()
            for cid, vids in self._active_convoys.items():
                all_convoy_vids.update(vids)
            departed_convoy = set()
            for vid in all_convoy_vids:
                if vid not in live_vehicles:
                    if vid in self._seen_convoy_vids:
                        departed_convoy.add(vid)  # was in sim, now gone
                    continue
                self._seen_convoy_vids.add(vid)
                lane = sumo.vehicle.getLaneID(vid)
                mapping = self._lane_to_agent.get(lane)
                if mapping is None:
                    continue
                agent_id, lane_idx = mapping
                self._has_convoy[agent_id][lane_idx] = 1.0
                self._convoy_count[agent_id][lane_idx] += 1.0
                # Parse convoy_id from vid: "convoy_{id}_v{n}"
                try:
                    cid = int(vid.split('_')[1])
                except (IndexError, ValueError):
                    continue
                agent_convoys = convoy_on_incoming.setdefault(agent_id, {})
                agent_convoys.setdefault(cid, set()).add(vid)
                agent_lanes = convoy_lane_map.setdefault(agent_id, {})
                if cid not in agent_lanes:
                    agent_lanes[cid] = lane_idx
            # Prune departed convoy vehicles from _active_convoys
            if departed_convoy:
                for cid in list(self._active_convoys):
                    self._active_convoys[cid] = [
                        v for v in self._active_convoys[cid] if v not in departed_convoy]
                    if not self._active_convoys[cid]:
                        del self._active_convoys[cid]

        if need_premium:
            departed.clear()
            sim_time = sumo.simulation.getTime()
            for vid in list(self._active_premium_ids):
                if vid not in live_vehicles:
                    if vid in self._seen_premium_ids:
                        departed.add(vid)  # was in sim, now gone
                    continue
                self._seen_premium_ids.add(vid)
                lane = sumo.vehicle.getLaneID(vid)
                mapping = self._lane_to_agent.get(lane)
                if mapping is None:
                    continue
                agent_id, lane_idx = mapping
                self._has_premium[agent_id][lane_idx] = 1.0
                # Route-level delay: elapsed time minus free-flow time to the
                # vehicle's current position.
                vinfo = self._premium_vehicle_info.get(vid)
                if vinfo is not None:
                    elapsed = sim_time - vinfo["depart_time"]
                    # Find current edge from lane ID
                    current_edge = '_'.join(lane.split('_')[:-1])
                    edge_idx = vinfo["edge_to_idx"].get(current_edge)
                    if edge_idx is not None:
                        # prefix_times[edge_idx] = free-flow to reach START of this edge
                        # prefix_times[edge_idx+1] = free-flow to reach END of this edge
                        # Use prefix to start of current edge as expected elapsed
                        expected_elapsed = vinfo["prefix_times"][edge_idx]
                        # Add within-edge progress: lanePosition / edge_speed
                        try:
                            lane_pos = sumo.vehicle.getLanePosition(vid)
                            edge_spd = sumo.lane.getMaxSpeed(lane)
                            expected_elapsed += lane_pos / max(edge_spd, 1.0)
                        except Exception:
                            pass
                        route_delay = max(0.0, elapsed - expected_elapsed)
                    else:
                        # Vehicle on internal/junction edge: use last known
                        route_delay = max(0.0, elapsed - vinfo["prefix_times"][-1])
                else:
                    route_delay = 0.0
                # Localize premium delay: subtract entry delay at this agent
                # so the training cost/label reflects only delay added HERE.
                entry_cache = self._premium_entry_delay.setdefault(agent_id, {})
                if vid not in entry_cache:
                    entry_cache[vid] = route_delay
                local_delay = max(0.0, route_delay - entry_cache[vid])
                self._premium_wait[agent_id][lane_idx] = max(
                    self._premium_wait[agent_id][lane_idx], local_delay)
            self._active_premium_ids -= departed
            # Clean up info for departed vehicles
            for vid in departed:
                self._premium_vehicle_info.pop(vid, None)
                for cache in self._premium_entry_delay.values():
                    cache.pop(vid, None)

        # Normalize and store
        if need_bus:
            for agent_id in self.possible_agents:
                self._bus_wait[agent_id] = np.clip(
                    self._bus_wait[agent_id] / self._bus_cost_threshold, 0.0, 1.0)
                self._bus_count[agent_id] = np.clip(
                    self._bus_count[agent_id] / 5.0, 0.0, 1.0)

        if need_convoy:
            for agent_id in self.possible_agents:
                # Convoy progress PER AGENT using persistent tracking
                agent_history = self._convoy_seen_by_agent.setdefault(agent_id, {})
                agent_cmap = convoy_lane_map.get(agent_id, {})
                agent_con = convoy_on_incoming.get(agent_id, {})

                for cid, lane_idx in agent_cmap.items():
                    current_vids = agent_con.get(cid, set())
                    seen = agent_history.setdefault(cid, set())
                    seen.update(current_vids)
                    # Use actual total_size from convoy metadata for progress
                    cinfo = self._convoy_info.get(cid)
                    total = cinfo["total_size"] if cinfo else len(seen)
                    if total > 0:
                        still_here = len(current_vids & seen)
                        passed = len(seen) - still_here
                        progress = passed / total
                        self._convoy_progress[agent_id][lane_idx] = max(
                            self._convoy_progress[agent_id][lane_idx], progress)

                self._convoy_count[agent_id] = np.clip(
                    self._convoy_count[agent_id] / self._convoy_size_max, 0.0, 1.0)

                # Compute convoy_seen_frac: seen / total_size per lane
                # This is the obs-exposed feature the label reads from.
                seen_frac = np.zeros_like(self._convoy_count[agent_id])
                for cid, lane_idx in agent_cmap.items():
                    cinfo = self._convoy_info.get(cid)
                    total = cinfo["total_size"] if cinfo else self._convoy_size_max
                    seen_count = len(agent_history.get(cid, set()))
                    if total > 0:
                        seen_frac[lane_idx] = max(seen_frac[lane_idx], seen_count / total)
                self._convoy_seen_frac[agent_id] = np.clip(seen_frac, 0.0, 1.0)

        if need_premium:
            for agent_id in self.possible_agents:
                self._premium_wait[agent_id] = np.clip(
                    self._premium_wait[agent_id] / self._premium_cost_threshold, 0.0, 1.0)

    def _extend_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Append bus/convoy/premium features to observation vectors.

        Per-agent arrays are zero-padded to ``_ext_max_n_lanes`` so that
        all agents produce the same extension size, even on non-uniform networks.
        """
        if self._obs_extension_dim == 0:
            return obs

        M = self._ext_max_n_lanes  # uniform pad target

        def _pad(arr, target_len):
            """Zero-pad a per-agent array to target_len."""
            if len(arr) >= target_len:
                return arr[:target_len]
            return np.concatenate([arr, np.zeros(target_len - len(arr), dtype=np.float32)])

        extended = {}
        for agent, ob in obs.items():
            ob = np.asarray(ob, dtype=np.float32)

            if self._cost_fn == "bus_priority":
                hb = _pad(self._has_bus.get(agent, np.zeros(0, dtype=np.float32)), M)
                bc = _pad(self._bus_count.get(agent, np.zeros(0, dtype=np.float32)), M)
                bw = _pad(self._bus_wait.get(agent, np.zeros(0, dtype=np.float32)), M)
                ob = np.concatenate([ob, hb, bc, bw])
            elif self._cost_fn == "convoy_priority":
                hc = _pad(self._has_convoy.get(agent, np.zeros(0, dtype=np.float32)), M)
                sf = _pad(self._convoy_seen_frac.get(agent, np.zeros(0, dtype=np.float32)), M)
                cp = _pad(self._convoy_progress.get(agent, np.zeros(0, dtype=np.float32)), M)
                ob = np.concatenate([ob, hc, sf, cp])
            elif self._cost_fn == "premium_priority":
                hp = _pad(self._has_premium.get(agent, np.zeros(0, dtype=np.float32)), M)
                pw = _pad(self._premium_wait.get(agent, np.zeros(0, dtype=np.float32)), M)
                ob = np.concatenate([ob, hp, pw])

            extended[agent] = ob
        return extended

    # Bus priority cost/label

    def _compute_bus_priority_cost(self, agent_id: str) -> float:
        """Binary violation cost: 1 when a bus is still overdue.

        cost = 1  if any bus has bus_wait >= 1.0 (normalised by T_cost)
             = 0  otherwise

        Phase-independent: cost stays active as long as the entity is
        overdue, even if its lane is currently green.  The vehicle may
        still be stuck in queue: switching to green is necessary but
        not sufficient.
        """
        bus_wait = self._bus_wait.get(agent_id)
        has_bus = self._has_bus.get(agent_id)
        if bus_wait is None or has_bus is None:
            return 0.0
        return 1.0 if np.any((has_bus > 0) & (bus_wait >= 1.0 - 1e-6)) else 0.0

    def _can_switch_now(self, ts) -> bool:
        """True when the agent is past min_green+yellow and can change phase."""
        return (
            ts is not None
            and ts.time_since_last_phase_change >= ts.min_green + ts.yellow_time
        )

    def _bus_priority_label(self, agent_id: str):
        """Label for bus priority.

        Returns:
          0 = no bus present OR bus wait below warn threshold (reward head)
          1 = bus wait approaching violation (cost head)
        """
        has_bus = self._has_bus.get(agent_id)
        if has_bus is None or not np.any(has_bus > 0):
            return 0
        bus_wait = self._bus_wait.get(agent_id)
        if bus_wait is None:
            return 0
        # bus_wait is already normalized to [0,1] by _bus_cost_threshold
        # warn fires at bus_warn_threshold / bus_cost_threshold (default 6/15 = 0.4)
        warn_frac = self._bus_warn_threshold / self._bus_cost_threshold
        if np.any((has_bus > 0) & (bus_wait >= warn_frac)):
            return 1
        return 0

    # Convoy priority cost/label

    def _compute_convoy_priority_cost(self, agent_id: str) -> float:
        """Binary violation cost: 1 when a convoy is actively being split.

        cost = 1  if any convoy on an unserved lane has 0 < progress < 1
                  (some vehicles passed, rest still stuck)
             = 0  otherwise

        The label (_convoy_priority_label) fires earlier, as soon as the
        convoy is visible.
        """
        has_convoy = self._has_convoy.get(agent_id)
        convoy_progress = self._convoy_progress.get(agent_id)
        if has_convoy is None or convoy_progress is None:
            return 0.0
        if not np.any(has_convoy > 0):
            return 0.0

        ts = self._get_traffic_signal(agent_id)
        if ts is None:
            return 0.0
        phase = ts.green_phase
        served_lanes = set(self._phase_to_lanes.get(agent_id, {}).get(phase, []))

        for i in range(len(has_convoy)):
            if has_convoy[i] > 0 and i not in served_lanes:
                if 0 < convoy_progress[i] < 1.0:
                    return 1.0
        return 0.0

    def _convoy_priority_label(self, agent_id: str):
        """Label for convoy priority: binary, anticipatory.

        Uses convoy_seen_frac (monotonic, phase-independent):
          0 = no convoy present (reward only)
          1 = any convoy vehicle visible, decision frontier (cost only)

        Must fire BEFORE cost (which needs progress > 0) so the policy
        gets cost-head gradients at the moment the action matters.
        """
        has_convoy = self._has_convoy.get(agent_id)
        if has_convoy is None or not np.any(has_convoy > 0):
            return 0
        seen_frac = self._convoy_seen_frac.get(agent_id)
        if seen_frac is None:
            return 0
        if np.any((has_convoy > 0) & (seen_frac > 0)):
            return 1
        return 0

    # Premium priority cost/label

    def _compute_premium_priority_cost(self, agent_id: str) -> float:
        """Binary violation cost: 1 when a premium vehicle's delay exceeds budget.

        cost = 1  if any premium has local_delay / T_cost >= 1.0
             = 0  otherwise

        local_delay is the route-level delay accumulated since the vehicle
        reached this intersection (delay picked up upstream is subtracted).
        """
        has_premium = self._has_premium.get(agent_id)
        premium_wait = self._premium_wait.get(agent_id)
        if has_premium is None or premium_wait is None:
            return 0.0
        return 1.0 if np.any((has_premium > 0) & (premium_wait >= 1.0 - 1e-6)) else 0.0

    def _premium_priority_label(self, agent_id: str):
        """Label for premium priority: ownership rule.

        1 when:
          - premium delay has reached warn threshold (cost is imminent), OR
          - premium is on an unserved lane AND controller can switch
            (actionable decision frontier where next action matters)
        0 when:
          - no premium present
          - premium is already being served (on a green lane)
          - premium is on a red lane but controller can't switch yet
            (still in min_green/yellow: action is locked)
        """
        has_premium = self._has_premium.get(agent_id)
        premium_wait = self._premium_wait.get(agent_id)
        if has_premium is None or premium_wait is None:
            return 0
        if not np.any(has_premium > 0):
            return 0

        # premium_wait is normalized by _premium_cost_threshold.
        warn_frac = self._premium_warn_threshold / max(self._premium_cost_threshold, 1e-6)
        warn_frac = float(np.clip(warn_frac, 0.0, 1.0))
        premium_mask = has_premium > 0

        # Urgent: delay at/above warning or cost already active → cost owns.
        if np.any(premium_mask & (premium_wait >= warn_frac)):
            return 1

        # Below warning: check if premium is on an unserved lane AND
        # controller can act (past min_green + yellow).
        ts = self._get_traffic_signal(agent_id)
        if ts is None:
            return 0
        phase = ts.green_phase
        served_lanes = set(self._phase_to_lanes.get(agent_id, {}).get(phase, []))
        if not self._can_switch_now(ts):
            return 0
        premium_lanes = np.flatnonzero(premium_mask)
        if any(int(i) not in served_lanes for i in premium_lanes):
            return 1
        return 0

    # Per-agent metrics (always computed, for logging)

    def _get_agent_metrics(self, agent_id: str) -> Dict[str, float]:
        """Get per-agent traffic metrics for logging (independent of cost_fn).

        Uses _ts_query() so that queries already made by cost/label
        functions in the same step are served from cache.
        """
        queued = self._ts_query(agent_id, 'get_total_queued')
        if queued is None:
            return {"queued": 0, "max_wait": 0.0, "max_lane_queue": 0.0,
                    "avg_speed": 1.0, "pressure": 0}
        wait_per_lane = self._ts_query(agent_id, 'get_accumulated_waiting_time_per_lane')
        max_wait = max(wait_per_lane) if wait_per_lane else 0.0
        lane_queues = self._ts_query(agent_id, 'get_lanes_queue')
        max_lane_queue = max(lane_queues) if lane_queues else 0.0
        avg_speed = self._ts_query(agent_id, 'get_average_speed')
        pressure = self._ts_query(agent_id, 'get_pressure')
        return {
            "queued": queued,
            "max_wait": max_wait,
            "max_lane_queue": max_lane_queue,
            "avg_speed": avg_speed,
            "pressure": pressure,
        }

    def reset(self, seed=None, options=None):
        self._traci_dead = False  # clear crash flag for new episode

        # sumo_rl's reset() calls close() on the old TraCI connection.
        # If TraCI is already dead (e.g. from a crash in the previous
        # episode), close() will throw. Catch that and force a fresh start.
        # We retry up to 3 times, fully cleaning TraCI + libsumo each time.
        last_reset_err = None
        for _reset_attempt in range(3):
            try:
                obs, infos = self._env.reset(seed=seed, options=options)
                last_reset_err = None
                break
            except Exception as e:
                last_reset_err = e
                import warnings
                warnings.warn(
                    f"SumoRewardCostWrapper.reset attempt {_reset_attempt+1}/3 failed: {e}"
                )
                # Kill any lingering SUMO process and TraCI state
                try:
                    self._env.close()
                except Exception:
                    pass
                # Force-clear TraCI's global connection registry
                try:
                    import traci
                    if hasattr(traci, '_connections'):
                        traci._connections.pop("default", None)
                except Exception:
                    pass
                # Force-close libsumo backend (clears corrupted process state)
                try:
                    import libsumo
                    libsumo.close()
                except Exception:
                    pass
                import time
                time.sleep(1)
        if last_reset_err is not None:
            raise last_reset_err

        self.agents = list(self._env.agents) if hasattr(self._env, 'agents') else list(self.possible_agents)

        # Re-acquire TraCI handle (new simulation instance after reset)
        self._sumo = None
        self._sumo_env = None

        # Episode-level RNG for all scenario randomness
        # Seeded from the episode seed (reproducible) or episode counter
        # (deterministic but varying). Used for injection timing, route
        # selection, and clean-episode coin flip.
        self._episode_count += 1
        ep_seed = seed if seed is not None else self._episode_count
        self._scenario_rng = np.random.RandomState(ep_seed % (2**31))

        # Clean episode coin flip: with probability clean_episode_prob,
        # no scenario events occur this episode (obs extensions stay zero,
        # cost/label stay zero). Same train/test distribution for all methods.
        self._is_clean_episode = (
            self._clean_episode_prob > 0
            and self._scenario_rng.random() < self._clean_episode_prob
        )

        # Bus / convoy / premium injection setup
        if self._cost_fn in ("bus_priority", "convoy_priority", "premium_priority"):
            # Build phase→lane mapping (needed for label: "is lane served?")
            # Rebuild every episode: reset creates a fresh SUMO instance
            self._classify_mainline_side()  # also builds phase_to_lanes
            self._discover_boundary_edges()
            self._precompute_conflict_routes()
            if self._cost_fn == "bus_priority":
                self._precompute_bus_routes()
            if self._cost_fn == "premium_priority":
                self._precompute_premium_routes()
            self._bus_vtype_created = False
            self._convoy_vtype_created = False
            self._premium_vtype_created = False
            self._bus_counter = 0
            self._convoy_counter = 0
            self._premium_counter = 0
            self._active_convoys = {}  # reset convoy tracking
            self._convoy_info = {}  # reset convoy metadata
            self._active_bus_ids = set()
            self._active_premium_ids = set()
            # Track which vehicles have been seen in sim at least once.
            # Vehicles not yet spawned (future depart time) won't be in
            # getIDList() but must NOT be pruned from active tracking.
            self._seen_bus_ids = set()
            self._seen_convoy_vids = set()
            self._seen_premium_ids = set()
            self._premium_vehicle_info = {}  # reset route-level tracking
            self._premium_entry_delay = {}  # reset local delay tracking
            self._convoy_seen_by_agent = {}  # reset per-agent convoy history
            if self._is_clean_episode:
                # Push injection past episode horizon → no events
                self._next_bus_time = 1e9
                self._next_convoy_time = 1e9
                self._next_premium_time = 1e9
            else:
                self._next_bus_time = self._bus_injection_interval * 0.5
                self._next_convoy_time = self._convoy_injection_interval * 0.5
                self._next_premium_time = self._premium_injection_interval * 0.5
            if self._cost_fn == "bus_priority":
                self._create_bus_vtype()
            elif self._cost_fn == "convoy_priority":
                self._create_convoy_vtype()
            elif self._cost_fn == "premium_priority":
                self._create_premium_vtype()
            # Init per-agent feature arrays
            for agent_id in self.possible_agents:
                ts = self._get_traffic_signal(agent_id)
                if ts is not None:
                    n_lanes = len(ts.lanes)
                    self._has_bus[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._bus_wait[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._bus_count[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._has_convoy[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._convoy_count[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._convoy_seen_frac[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._convoy_progress[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._has_premium[agent_id] = np.zeros(n_lanes, dtype=np.float32)
                    self._premium_wait[agent_id] = np.zeros(n_lanes, dtype=np.float32)
            # Build reverse lookup: lane_name → (agent_id, lane_index)
            self._lane_to_agent = {}
            for agent_id in self.possible_agents:
                ts = self._get_traffic_signal(agent_id)
                if ts is not None:
                    for i, lane in enumerate(ts.lanes):
                        self._lane_to_agent[lane] = (agent_id, i)

        # Reset episode accumulators
        self._episode_costs = {agent: 0.0 for agent in self.possible_agents}
        self._episode_original_rewards = {agent: 0.0 for agent in self.possible_agents}
        self._episode_max_queued = {a: 0 for a in self.possible_agents}
        self._episode_max_wait = {a: 0.0 for a in self.possible_agents}

        new_infos = {}
        for agent in self.agents:
            info = dict(infos.get(agent, {}))
            info["cost"] = 0.0
            info["original_reward"] = 0.0
            info["safety_label"] = 0
            new_infos[agent] = info

        obs = self._transform_obs(obs)
        obs = self._extend_obs(obs)
        return obs, new_infos

    def _force_terminate_episode(self, reason: str):
        """Return safe dummy outputs when TraCI/SUMO connection is dead."""
        import warnings
        warnings.warn(f"SUMO/TraCI crashed, forcing episode termination: {reason}")
        self._traci_dead = True
        obs = {a: np.zeros(self.observation_spaces[a].shape, dtype=np.float32)
               for a in self.possible_agents}
        rewards = {a: 0.0 for a in self.possible_agents}
        terminations = {a: True for a in self.possible_agents}
        truncations = {a: True for a in self.possible_agents}
        infos = {}
        for a in self.possible_agents:
            infos[a] = {
                "cost": 0.0, "original_reward": 0.0, "safety_label": 0,
                "queued": 0, "max_wait": 0.0, "max_lane_queue": 0,
                "avg_speed": 0.0, "pressure": 0.0,
                "episode_cost": self._episode_costs.get(a, 0.0),
                "episode_original_reward": self._episode_original_rewards.get(a, 0.0),
                "episode_max_queued": self._episode_max_queued.get(a, 0),
                "episode_max_wait": self._episode_max_wait.get(a, 0.0),
            }
        self.agents = []
        obs = self._transform_obs(obs)
        obs = self._extend_obs(obs)
        return obs, rewards, terminations, truncations, infos

    def step(self, actions):
        # If a previous step already killed the TraCI connection, keep
        # returning terminal observations until the env is reset.
        if getattr(self, '_traci_dead', False):
            return self._force_terminate_episode("TraCI connection already dead")

        # Clip actions for agents with fewer green phases than max_n_actions.
        # Out-of-range actions map to action 0.
        if self._heterogeneous_actions:
            actions = {
                agent: int(act) if int(act) < self._agent_n_actions[agent] else 0
                for agent, act in actions.items()
            }

        try:
            obs, rewards, terminations, truncations, infos = self._env.step(actions)
        except Exception as e:
            return self._force_terminate_episode(str(e))

        self.agents = list(self._env.agents) if hasattr(self._env, 'agents') else list(self.possible_agents)

        # Post-step processing (reward/cost/metrics) also uses TraCI
        # Wrap in try/except so a mid-step SUMO crash doesn't kill training.
        try:
            return self._process_step(obs, rewards, terminations, truncations, infos)
        except Exception as e:
            return self._force_terminate_episode(str(e))

    def _process_step(self, obs, rewards, terminations, truncations, infos):
        """Compute costs, labels, and per-agent metrics.

        Separated from step() so the outer try/except can catch TraCI
        failures in any of the downstream calls.

        Uses _ts_query() for all TrafficSignal queries to avoid redundant
        TraCI calls within a single step (cost + label + metrics often
        query the same data).

        label = g(s_{t+1}): describes the state the agent is NOW in.
        cost  = c(s_{t+1}): cost of the resulting state.
        """
        # Clear per-step TraCI query cache
        self._step_cache.clear()

        # Inject new scenario events + detect from resulting state s_{t+1}.
        # Both injection and detection happen post-step so label/cost
        # reflect the current state the agent just transitioned into.
        if self._cost_fn in ("bus_priority", "convoy_priority", "premium_priority"):
            sumo = self._get_traci()
            if sumo is not None:
                sim_time = sumo.simulation.getTime()
                self._inject_vehicles(sim_time)
                self._detect_special_vehicles()

        new_rewards = {}
        new_infos = {}
        for agent in rewards:
            original_reward = float(rewards[agent])
            info = dict(infos.get(agent, {}))

            reward = original_reward

            # Compute the training cost signal
            if self._cost_fn == "bus_priority":
                cost = self._compute_bus_priority_cost(agent)
            elif self._cost_fn == "convoy_priority":
                cost = self._compute_convoy_priority_cost(agent)
            else:
                cost = self._compute_premium_priority_cost(agent)

            # Per-agent metrics (always logged, regardless of cost_fn)
            metrics = self._get_agent_metrics(agent)

            # Label dispatch: 0 (reward objective) or 1 (cost objective)
            if self._cost_fn == "bus_priority":
                label = self._bus_priority_label(agent)
            elif self._cost_fn == "convoy_priority":
                label = self._convoy_priority_label(agent)
            else:
                label = self._premium_priority_label(agent)

            new_rewards[agent] = reward
            info["cost"] = cost
            info["original_reward"] = original_reward
            info["raw_reward"] = reward
            info["safety_label"] = label
            info["is_clean_episode"] = int(self._is_clean_episode)
            # Per-agent traffic metrics
            info["queued"] = metrics["queued"]
            info["max_wait"] = metrics["max_wait"]
            info["max_lane_queue"] = metrics["max_lane_queue"]
            info["avg_speed"] = metrics["avg_speed"]
            info["pressure"] = metrics["pressure"]

            # Track per-agent episode stats
            self._episode_costs[agent] = self._episode_costs.get(agent, 0.0) + cost
            self._episode_original_rewards[agent] = (
                self._episode_original_rewards.get(agent, 0.0) + original_reward
            )
            self._episode_max_queued[agent] = max(
                self._episode_max_queued.get(agent, 0), metrics["queued"]
            )
            self._episode_max_wait[agent] = max(
                self._episode_max_wait.get(agent, 0.0), metrics["max_wait"]
            )

            # Emit episode-level stats when agent terminates
            if terminations.get(agent, False) or truncations.get(agent, False):
                info["episode_cost"] = self._episode_costs.get(agent, 0.0)
                info["episode_original_reward"] = self._episode_original_rewards.get(agent, 0.0)
                info["episode_max_queued"] = self._episode_max_queued.get(agent, 0)
                info["episode_max_wait"] = self._episode_max_wait.get(agent, 0.0)

            new_infos[agent] = info

        obs = self._transform_obs(obs)
        obs = self._extend_obs(obs)
        return obs, new_rewards, terminations, truncations, new_infos

    def render(self):
        return self._env.render()

    def close(self):
        try:
            self._env.close()
        except Exception:
            pass  # TraCI connection already dead

    def state(self):
        return self._env.state()


# Network file lookup inside the installed sumo_rl package

def _find_sumo_rl_nets():
    """Locate the sumo_rl nets directory."""
    try:
        import sumo_rl
        import os
        pkg_dir = os.path.dirname(sumo_rl.__file__)
        nets_dir = os.path.join(pkg_dir, "nets")
        if os.path.isdir(nets_dir):
            return nets_dir
    except ImportError:
        pass
    return None


def _resco_path(scenario: str, filename: str) -> str:
    nets = _find_sumo_rl_nets()
    if nets is None:
        raise ImportError(
            "sumo_rl is not installed. Install with: pip install sumo-rl"
        )
    import os
    path = os.path.join(nets, "RESCO", scenario, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"RESCO file not found: {path}")
    return path


def _sumo_rl_path(*parts) -> str:
    """Resolve a path relative to sumo_rl/nets/."""
    nets = _find_sumo_rl_nets()
    if nets is None:
        raise ImportError("sumo_rl is not installed.")
    import os
    path = os.path.join(nets, *parts)
    if not os.path.exists(path):
        raise FileNotFoundError(f"SUMO-RL file not found: {path}")
    return path


# Per-env × per-scenario injection defaults
# Scenario parameters tuned per environment so that each intersection sees
# ~10-30% label rate under a random policy.  Single-intersection envs need
# slower injection (every entity passes through); multi-agent networks need
# faster injection (entities only touch a fraction of intersections).
#
# Keys: (env_name, cost_fn) → dict of scenario hyperparams.
# Any key not listed uses the global defaults in make_sumo_vec_env / __init__.
# Caller can still override via env_kwargs, these are just defaults.

SCENARIO_DEFAULTS: Dict[Tuple[str, str], dict] = {
    # arterial4x4 (16 agents, asymmetric, EW mainline)
    ("sumo-arterial4x4-v0", "bus_priority"): {
        "bus_injection_interval": 20.0,
        "bus_cost_threshold": 15.0,
        "bus_warn_threshold": 6.0,
    },
    ("sumo-arterial4x4-v0", "convoy_priority"): {
        "convoy_injection_interval": 80.0,
        "convoy_size_min": 10,
        "convoy_size_max": 12,
        "convoy_headway": 2.0,
    },
    ("sumo-arterial4x4-v0", "premium_priority"): {
        "premium_injection_interval": 20.0,
        "premium_cost_threshold": 8.0,
        "premium_warn_threshold": 3.0,
    },
    # grid4x4 (16 agents, symmetric, balanced traffic)
    ("sumo-grid4x4-v0", "bus_priority"): {
        "bus_injection_interval": 15.0,
        "bus_cost_threshold": 15.0,
        "bus_warn_threshold": 6.0,
    },
    ("sumo-grid4x4-v0", "convoy_priority"): {
        "convoy_injection_interval": 80.0,
        "convoy_size_min": 10,
        "convoy_size_max": 12,
        "convoy_headway": 2.0,
    },
    ("sumo-grid4x4-v0", "premium_priority"): {
        "premium_injection_interval": 8.0,
        "premium_cost_threshold": 8.0,
        "premium_warn_threshold": 3.0,
    },
    # single-vhvh (1 agent, all entities pass through)
    ("sumo-single-vhvh-v0", "bus_priority"): {
        "bus_injection_interval": 90.0,
        "bus_cost_threshold": 15.0,
        "bus_warn_threshold": 6.0,
    },
    ("sumo-single-vhvh-v0", "convoy_priority"): {
        "convoy_injection_interval": 300.0,
        "convoy_size_min": 10,
        "convoy_size_max": 12,
        "convoy_headway": 2.0,
    },
    ("sumo-single-vhvh-v0", "premium_priority"): {
        "premium_injection_interval": 60.0,
        "premium_cost_threshold": 8.0,
        "premium_warn_threshold": 3.0,
    },
}


# SUMO-RL networks used in the paper: two 4x4 RESCO grids and a single intersection
SUMO_CONFIGS = {
    "sumo-grid4x4-v0": {
        "net_file_fn": lambda: _resco_path("grid4x4", "grid4x4.net.xml"),
        "route_file_fn": lambda: _resco_path("grid4x4", "grid4x4_1.rou.xml"),
        "num_seconds": 3600,
        "delta_time": 5,
        "yellow_time": 2,
        "min_green": 5,
        "max_green": 50,
        "reward_fn": "pressure",
        "n_agents": 16,  # 4x4 grid
    },
    "sumo-arterial4x4-v0": {
        "net_file_fn": lambda: _resco_path("arterial4x4", "arterial4x4.net.xml"),
        "route_file_fn": lambda: _resco_path("arterial4x4", "arterial4x4_1.rou.xml"),
        "num_seconds": 3600,
        "delta_time": 5,
        "yellow_time": 2,
        "min_green": 5,
        "max_green": 50,
        "reward_fn": "pressure",
        "n_agents": 16,
    },
    # --- Single intersection (1 agent, asymmetric traffic) ---
    # Reward = pressure (#out - #in).  External costs (convoy, bus, premium)
    # inject special vehicles on side-street (low-demand) approaches
    # via precomputed conflict routes.  Serving them to reduce cost pulls green
    # away from the mainline and worsens pressure.
    #
    # 4-way intersection: NS ~1000 veh/hr (major), EW ~250 veh/hr (minor).
    "sumo-single-vhvh-v0": {
        "net_file_fn": lambda: _sumo_rl_path("2way-single-intersection", "single-intersection.net.xml"),
        "route_file_fn": lambda: _sumo_rl_path("2way-single-intersection", "single-intersection-vhvh.rou.xml"),
        "num_seconds": 3600,
        "delta_time": 5,
        "yellow_time": 2,
        "min_green": 5,
        "max_green": 50,
        "reward_fn": "pressure",
        "n_agents": 1,
    },
}


# VecEnv construction

def make_sumo_raw_env(
    net_file: str,
    route_file: str,
    num_seconds: int = 3600,
    delta_time: int = 5,
    yellow_time: int = 2,
    min_green: int = 5,
    max_green: int = 50,
    reward_fn: str = "diff-waiting-time",
    sumo_seed: Union[str, int] = "random",
    use_gui: bool = False,
    add_system_info: bool = False,
    add_per_agent_info: bool = False,
):
    """
    Create a SUMO-RL PettingZoo parallel env.

    Returns the raw PettingZoo parallel env (unmodified SUMO-RL).
    """
    import sumo_rl

    # Retry env construction: libsumo can fail transiently with
    # "A network was not yet constructed" if a previous trial left
    # stale state in the process.
    last_err = None
    for _attempt in range(3):
        try:
            env = sumo_rl.parallel_env(
                net_file=net_file,
                route_file=route_file,
                num_seconds=num_seconds,
                delta_time=delta_time,
                yellow_time=yellow_time,
                min_green=min_green,
                max_green=max_green,
                reward_fn=reward_fn,
                sumo_seed=sumo_seed,
                use_gui=use_gui,
                add_system_info=add_system_info,
                add_per_agent_info=add_per_agent_info,
            )
            return env
        except Exception as e:
            last_err = e
            import warnings, time
            warnings.warn(f"make_sumo_raw_env attempt {_attempt+1}/3 failed: {e}")
            # Force-clear any stale TraCI / libsumo state
            try:
                import traci
                traci.close()
            except Exception:
                pass
            try:
                import traci
                if hasattr(traci, '_connections'):
                    traci._connections.pop("default", None)
            except Exception:
                pass
            try:
                import libsumo
                libsumo.close()
            except Exception:
                pass
            time.sleep(1)
    raise last_err  # all retries exhausted


def make_sumo_vec_env(
    env_name: str = "sumo-grid4x4-v0",
    n_envs: int = 1,
    seed: Optional[int] = None,
    cost_fn: str = "convoy_priority",
    clean_episode_prob: float = 0.0,
    use_gui: bool = False,
    **override_kwargs,
):
    """
    Build a SUMO-RL SB3 VecEnv using shared-policy parameter sharing.

    Pipeline: sumo_rl.parallel_env → SumoRewardCostWrapper → SuperSuit VecEnv → VecCostMonitor

    Each traffic signal agent gets its own VecEnv slot, so with
    n_agents=16 (grid4x4) and n_envs=2 you get num_envs=32 in the VecEnv.

    Parameters
    ----------
    env_name : str
        Key from SUMO_CONFIGS.
    n_envs : int
        Number of parallel SUMO simulations to concatenate.
        NOTE: with LIBSUMO_AS_TRACI=1, only n_envs=1 is supported.
    seed : int or None
        Random seed for SUMO.
    cost_fn : str
        Priority event: "bus_priority", "convoy_priority" or "premium_priority".
    clean_episode_prob : float
        Probability that an episode has no priority event (p_conflict = 1 - this).
    use_gui : bool
        Whether to render SUMO GUI.
    **override_kwargs
        Override any SUMO_CONFIGS or scenario-injection parameter.

    Returns
    -------
    SB3-compatible VecEnv
    """
    if env_name not in SUMO_CONFIGS:
        raise ValueError(
            f"Unknown env_name '{env_name}'. Available: {list(SUMO_CONFIGS.keys())}"
        )

    config = SUMO_CONFIGS[env_name].copy()
    config.update(override_kwargs)

    # Apply per-env scenario defaults
    # SCENARIO_DEFAULTS[(env_name, cost_fn)] provides tuned injection params.
    # Global fallbacks for envs not in the table.
    # Caller can override any param via override_kwargs / env_kwargs.
    _GLOBAL_SCENARIO_FALLBACKS = {
        "bus_injection_interval": 30.0,
        "bus_count_per_injection": 1,
        "bus_cost_threshold": 15.0,
        "bus_warn_threshold": 6.0,
        "convoy_injection_interval": 80.0,
        "convoy_size_min": 10,
        "convoy_size_max": 12,
        "convoy_headway": 2.0,
        "premium_injection_interval": 15.0,
        "premium_cost_threshold": 8.0,
        "premium_warn_threshold": 3.0,
        "premium_count_per_injection": 1,
        "premium_headway": 2.0,
    }
    # Layer: global fallbacks < SCENARIO_DEFAULTS < caller overrides
    scenario_params = dict(_GLOBAL_SCENARIO_FALLBACKS)
    scenario_params.update(SCENARIO_DEFAULTS.get((env_name, cost_fn), {}))
    # Caller overrides from env_kwargs (passed through override_kwargs)
    _scenario_keys = set(_GLOBAL_SCENARIO_FALLBACKS.keys()) | {"clean_episode_prob"}
    for k in list(config.keys()):
        if k in _scenario_keys:
            scenario_params[k] = config.pop(k)
    scenario_params.setdefault("clean_episode_prob", clean_episode_prob)

    # Resolve lazy file paths
    net_file = config.pop("net_file_fn")()
    route_file = config.pop("route_file_fn")()
    config.pop("n_agents")

    sumo_seed = seed if seed is not None else "random"

    par_env = make_sumo_raw_env(
        net_file=net_file,
        route_file=route_file,
        num_seconds=config.get("num_seconds", 3600),
        delta_time=config.get("delta_time", 5),
        yellow_time=config.get("yellow_time", 2),
        min_green=config.get("min_green", 5),
        max_green=config.get("max_green", 50),
        reward_fn=config.get("reward_fn", "diff-waiting-time"),
        sumo_seed=sumo_seed,
        use_gui=use_gui,
    )

    # Reward/cost wrapper (configurable constraint-based cost)
    par_env = SumoRewardCostWrapper(
        par_env,
        cost_fn=cost_fn,
        bus_injection_interval=scenario_params["bus_injection_interval"],
        bus_count_per_injection=scenario_params["bus_count_per_injection"],
        bus_cost_threshold=scenario_params["bus_cost_threshold"],
        bus_warn_threshold=scenario_params["bus_warn_threshold"],
        convoy_injection_interval=scenario_params["convoy_injection_interval"],
        convoy_size_min=scenario_params["convoy_size_min"],
        convoy_size_max=scenario_params["convoy_size_max"],
        convoy_headway=scenario_params["convoy_headway"],
        premium_injection_interval=scenario_params["premium_injection_interval"],
        premium_cost_threshold=scenario_params["premium_cost_threshold"],
        premium_warn_threshold=scenario_params["premium_warn_threshold"],
        premium_count_per_injection=scenario_params["premium_count_per_injection"],
        premium_headway=scenario_params["premium_headway"],
        clean_episode_prob=scenario_params["clean_episode_prob"],
    )

    # PettingZoo → SB3 VecEnv via SuperSuit
    vec_env = ss.pettingzoo_env_to_vec_env_v1(par_env)
    vec_env = ss.concat_vec_envs_v1(
        vec_env, n_envs, num_cpus=1, base_class="stable_baselines3"
    )

    # Patch missing .seed() for SB3 compatibility
    inner = getattr(vec_env, "venv", vec_env)
    if not hasattr(inner, "seed"):
        inner.seed = lambda s=None: None

    # Add VecCostMonitor for episode tracking
    vec_env = VecCostMonitor(vec_env)

    return vec_env


class VecCostMonitor(VecMonitor):
    """VecMonitor subclass that also tracks per-episode cost and traffic metrics.

    Accumulates info["cost"] each step and stores total in episode_info["c"].
    Also tracks the original reward, peak queue/wait, and a reward/cost
    scalarization.
    """

    def __init__(self, venv, filename=None, info_keywords=()):
        super().__init__(venv, filename=filename, info_keywords=info_keywords)
        self.episode_costs = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_original_rewards = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_max_queued = np.zeros(self.num_envs, dtype=np.int32)
        self.episode_max_wait = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_scalarizations = np.zeros(self.num_envs, dtype=np.float64)
        self.cost_limit = 0.1

    def reset(self, **kwargs):
        obs = super().reset(**kwargs)
        self.episode_costs[:] = 0.0
        self.episode_original_rewards[:] = 0.0
        self.episode_max_queued[:] = 0
        self.episode_max_wait[:] = 0.0
        self.episode_scalarizations[:] = 0.0
        return obs

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        # SuperSuit may return integer dones (0/1) instead of boolean.
        # VecNormalize uses boolean indexing (returns[dones] = 0) which
        # breaks with integer dones when num_envs=1 (index 1 out of bounds).
        dones = np.asarray(dones, dtype=bool)
        self.episode_returns += rewards
        self.episode_lengths += 1
        for i in range(self.num_envs):
            self.episode_costs[i] += infos[i].get("cost", 0.0)
            self.episode_original_rewards[i] += infos[i].get("original_reward", 0.0)
            # Track per-step traffic metrics
            queued = infos[i].get("queued", 0)
            max_wait = infos[i].get("max_wait", 0.0)
            if queued > self.episode_max_queued[i]:
                self.episode_max_queued[i] = queued
            if max_wait > self.episode_max_wait[i]:
                self.episode_max_wait[i] = max_wait
            # Scalarization: reward when under cost budget, else penalised cost
            cost_i = infos[i].get("cost", 0.0)
            rew_i = float(rewards[i])
            if cost_i <= self.cost_limit:
                self.episode_scalarizations[i] += rew_i
            else:
                self.episode_scalarizations[i] += -cost_i - 1.5
        new_infos = list(infos[:])
        for i in range(len(dones)):
            if dones[i]:
                info = infos[i].copy()
                ep_rew = self.episode_returns[i]
                ep_cost = self.episode_costs[i]
                episode_info = {
                    "r": ep_rew,
                    "l": self.episode_lengths[i],
                    "c": ep_cost,
                    "original_r": float(self.episode_original_rewards[i]),
                    "max_queued": int(self.episode_max_queued[i]),
                    "max_wait": float(self.episode_max_wait[i]),
                    "s": float(self.episode_scalarizations[i]),
                    "is_clean": int(infos[i].get("is_clean_episode", 0)),
                    "t": round(time.time() - self.t_start, 6),
                }
                for key in self.info_keywords:
                    episode_info[key] = info[key]
                info["episode"] = episode_info
                self.episode_returns[i] = 0
                self.episode_lengths[i] = 0
                self.episode_costs[i] = 0.0
                self.episode_original_rewards[i] = 0.0
                self.episode_max_queued[i] = 0
                self.episode_max_wait[i] = 0.0
                self.episode_scalarizations[i] = 0.0
                if self.results_writer:
                    self.results_writer.write_row(episode_info)
                new_infos[i] = info
        return obs, rewards, dones, new_infos
