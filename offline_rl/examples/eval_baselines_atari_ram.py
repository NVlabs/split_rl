#!/usr/bin/env python3.10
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
Evaluate offline RL baselines on Atari RAM.

All methods share the same dataset and evaluation protocol: each policy is
evaluated over several env seeds x episodes.

Supported algorithms:
  - awr_gbrl_splitrl   : AWR-GBRL + SPLIT-RL guidance (our method)
  - awr_gbrl           : AWR-GBRL without guidance (ablation)
  - awr_gbrl_bc        : AWR-GBRL + BC (combined gradient, no SPLIT-RL)
  - awr_nn             : AWR with NN backbone (no BC)
  - awr_bc_nn          : AWR + BC with NN backbone
  - discrete_cql       : Conservative Q-Learning
  - discrete_bcq       : Batch-Constrained Q-Learning
  - discrete_dt        : Decision Transformer (sequence modelling)

Usage (hyperparameters for the paper runs are in config/atari.yaml; see
experiments/run_offline_rl.sh):
  python examples/eval_baselines_atari_ram.py \\
    --algo awr_gbrl_splitrl --env QbertNoFrameskip-v4 --dataset_steps 50000
"""

import argparse
import os
import re
import sys
from collections import OrderedDict
from pprint import pprint
from typing import List

import numpy as np

# Atari envs run in a separate CPU-only process (ale_subprocess/worker.py) so
# that ALE is never loaded into this CUDA process.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ale_subprocess import AtariSubprocVecEnv

import d3rlpy
from d3rlpy.algos.qlearning import AWRGBRLConfig, AWRNNConfig
from d3rlpy.dataset import InfiniteBuffer, ReplayBuffer
from d3rlpy.dataset.components import Episode
from d3rlpy.models.q_functions import QRQFunctionFactory
from d3rlpy.algos.transformer.action_samplers import SoftmaxTransformerActionSampler


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(f'Boolean value expected, got {v}')


def resolve_batch_size(args):
    if args.batch_size is None:
        args.batch_size = 1024 if args.algo.startswith("awr_gbrl") else 32
    return args.batch_size


def env_short_name(env_id: str) -> str:
    """QbertNoFrameskip-v4 -> qbert"""
    name = env_id.split("/")[-1]  # handle ALE/ prefix
    name = name.replace("NoFrameskip", "")
    # Strip version suffix -vN (any version number)
    name = re.sub(r'-v\d+$', '', name)
    return name.lower()


# ============================================================================
# Observation scaler helper
# ============================================================================

def _build_obs_scaler(obs_norm: str, episodes):
    """Build an observation scaler from dataset episodes.

    Args:
        obs_norm: 'none', 'standard', or 'minmax'.
        episodes: list of Episode objects.

    Returns:
        ObservationScaler or None.
    """
    if obs_norm == "none":
        return None

    all_obs = np.concatenate([ep.observations for ep in episodes], axis=0)

    if obs_norm == "standard":
        mean = all_obs.mean(axis=0).astype(np.float32)
        std = all_obs.std(axis=0).astype(np.float32)
        print(f"  Obs scaler: standard (mean~{mean.mean():.1f}, std~{std.mean():.1f})")
        return d3rlpy.preprocessing.StandardObservationScaler(mean=mean, std=std)
    elif obs_norm == "minmax":
        minimum = all_obs.min(axis=0).astype(np.float32)
        maximum = all_obs.max(axis=0).astype(np.float32)
        # Avoid division by zero for constant features; they map to -1.0.
        const_mask = maximum == minimum
        maximum[const_mask] = minimum[const_mask] + 1.0
        n_const = int(const_mask.sum())
        print(f"  Obs scaler: minmax ([{minimum.min():.0f},{maximum.max():.0f}], "
              f"{n_const} constant features clamped)")
        return d3rlpy.preprocessing.MinMaxObservationScaler(
            minimum=minimum, maximum=maximum)
    else:
        raise ValueError(f"Unknown obs_norm: {obs_norm!r}")


# ============================================================================
# Dataset loading
# ============================================================================

def load_atari_ram_npz(npz_path: str):
    """Load .npz Atari RAM dataset into d3rlpy Episodes.

    The .npz has: observations, actions, rewards, episode_terminals,
    episode_returns and episode_labels (1=expert, 0=random).
    episode_terminals are cumulative end indices (not per-step booleans).
    """
    data = np.load(npz_path, allow_pickle=True)
    observations = data["observations"].astype(np.float32)
    actions = data["actions"].astype(np.int64)
    rewards = data["rewards"].astype(np.float32)
    episode_terminals = data["episode_terminals"]

    episode_labels = data["episode_labels"]

    episodes = []
    start_idx = 0
    for ep_idx, end_idx in enumerate(episode_terminals):
        end_idx = int(end_idx)
        obs = observations[start_idx:end_idx]
        acts = actions[start_idx:end_idx].reshape(-1, 1)
        rews = rewards[start_idx:end_idx].reshape(-1, 1)

        label = float(episode_labels[ep_idx])

        ep = Episode(
            observations=obs,
            actions=acts,
            rewards=rews,
            terminated=True,
            expert_label=label,
        )
        episodes.append(ep)
        start_idx = end_idx

    n_episodes = len(episodes)
    returns = [float(ep.rewards.sum()) for ep in episodes]
    n_transitions = sum(len(ep.observations) for ep in episodes)
    print(f"    {n_episodes} episodes, {n_transitions:,} transitions")
    print(f"    Returns: {np.mean(returns):.1f} +/- {np.std(returns):.1f}")

    n_expert = int(np.sum(episode_labels == 1))
    print(f"    Episodes with expert_label=1: "
          f"{n_expert}/{len(episodes)}")
    if n_expert > 0:
        expert_returns = [
            returns[i] for i in range(len(returns))
            if episode_labels[i] == 1
        ]
        random_returns = [
            returns[i] for i in range(len(returns))
            if episode_labels[i] == 0
        ]
        print(f"    Expert: {len(expert_returns)} eps, "
              f"mean_return={np.mean(expert_returns):.1f}")
        print(f"    Random: {len(random_returns)} eps, "
              f"mean_return={np.mean(random_returns):.1f}")

    return episodes, returns


def is_expert_episode(episode):
    """Return True if the episode carries the expert guidance label."""
    return float(episode.expert_label) == 1.0


def truncate_dataset(episodes, returns, max_steps_per_category):
    """Truncate dataset to at most max_steps_per_category transitions per label.

    Each category (expert_label=1 and expert_label=0) is truncated independently
    to maintain 50/50 balance. At least one episode per category is always kept.

    Args:
        episodes: List of Episode objects.
        returns: Corresponding per-episode returns.
        max_steps_per_category: Max transitions for expert AND for random.

    Returns:
        (truncated_episodes, truncated_returns)
    """
    expert_eps = []
    expert_rets = []
    random_eps = []
    random_rets = []

    for ep, ret in zip(episodes, returns):
        if is_expert_episode(ep):
            expert_eps.append(ep)
            expert_rets.append(ret)
        else:
            random_eps.append(ep)
            random_rets.append(ret)

    def _truncate(eps_list, ret_list, max_steps):
        kept_eps = []
        kept_rets = []
        total = 0
        for ep, ret in zip(eps_list, ret_list):
            n = len(ep.observations)
            if total + n > max_steps and kept_eps:
                break
            kept_eps.append(ep)
            kept_rets.append(ret)
            total += n
        return kept_eps, kept_rets, total

    trunc_expert, trunc_expert_rets, n_expert = _truncate(
        expert_eps, expert_rets, max_steps_per_category)
    trunc_random, trunc_random_rets, n_random = _truncate(
        random_eps, random_rets, max_steps_per_category)

    result_eps = trunc_expert + trunc_random
    result_rets = trunc_expert_rets + trunc_random_rets

    print(f"  Dataset truncated to {max_steps_per_category:,} steps/category:")
    print(f"    Expert: {len(trunc_expert)} eps, {n_expert:,} transitions "
          f"(from {len(expert_eps)} eps)")
    print(f"    Random: {len(trunc_random)} eps, {n_random:,} transitions "
          f"(from {len(random_eps)} eps)")
    print(f"    Total:  {len(result_eps)} eps, {n_expert + n_random:,} transitions")

    return result_eps, result_rets


# ============================================================================
# Evaluation (RAM-based)
# ============================================================================

def _make_eval_env(env_id: str, n_envs: int = 1, seed: int = 0,
                   full_action_space: bool = False):
    """Create eval env(s) with the same wrappers as dataset generation.

    The envs run in the ALE worker process and only return RAM. When
    n_envs > 1, env i is seeded with seed + i.
    """
    env_kwargs = {}
    if full_action_space:
        env_kwargs["full_action_space"] = True
    return AtariSubprocVecEnv(
        env_id, n_envs=n_envs, seed=seed, preprocessing="sb3",
        env_kwargs=env_kwargs,
        wrapper_kwargs=dict(
            terminal_on_life_loss=False,
            clip_reward=False,
        ),
        return_obs=False,
    )


def evaluate_ram_policy(algo, env_id: str, n_episodes: int = 10,
                        n_eval_seeds: int = 1,
                        full_action_space: bool = False):
    """Evaluate on RAM Atari env using vectorized envs (one per seed).

    Creates n_eval_seeds envs with consecutive seeds (0, 1, ..., n-1) and
    steps them together until each has finished n_episodes episodes.

    Reports:
      - mean_return: mean of per-seed mean returns
      - std_return: std of per-seed mean returns
    """
    n_envs = n_eval_seeds
    vec_env = _make_eval_env(env_id, n_envs=n_envs, seed=0,
                             full_action_space=full_action_space)
    _, rams = vec_env.reset()
    obs = rams.astype(np.float32)  # (n_envs, 128)

    # Per-env tracking
    episode_returns = np.zeros(n_envs, dtype=np.float64)
    episode_counts = np.zeros(n_envs, dtype=np.int32)
    per_seed_returns: List[List[float]] = [[] for _ in range(n_envs)]
    all_actions = []

    while True:
        actions = algo.predict(obs)  # (n_envs,)
        act_ints = np.array([int(a) for a in actions])
        all_actions.extend(act_ints.tolist())

        _, rewards, dones, _, rams = vec_env.step(act_ints)
        obs = rams.astype(np.float32)  # RAM after step (auto-reset already happened)
        episode_returns += rewards

        for i in range(n_envs):
            if dones[i]:
                per_seed_returns[i].append(float(episode_returns[i]))
                episode_counts[i] += 1
                episode_returns[i] = 0.0

        # Stop when all envs have collected enough episodes
        if all(c >= n_episodes for c in episode_counts):
            break

    vec_env.close()

    # Compute per-seed means (only first n_episodes per seed)
    per_seed_means = [
        float(np.mean(rets[:n_episodes])) for rets in per_seed_returns
    ]

    action_counts = np.bincount(all_actions)
    total = len(all_actions)
    pct = action_counts / max(total, 1) * 100
    astr = ", ".join(f"{i}:{pct[i]:.1f}%" for i in range(len(action_counts)))
    n_total = n_envs * n_episodes
    print(f"    Actions: [{astr}]  (total={total}, {n_total} eps across {n_envs} seeds)")
    print(f"    Per-seed means: {[f'{m:.1f}' for m in per_seed_means]}")

    return {
        "eval/mean_return": float(np.mean(per_seed_means)),
        "eval/std_return": float(np.std(per_seed_means)),
    }


def evaluate_ram_policy_dt(algo, env_id: str, target_return: float,
                           n_episodes: int = 10,
                           n_eval_seeds: int = 1,
                           full_action_space: bool = False):
    """Evaluate Decision Transformer on RAM Atari env.

    DT needs a StatefulTransformerWrapper per env (tracks context history),
    so seeds (0, 1, ..., n_eval_seeds-1) are evaluated one after another.

    Reports:
      - mean_return: mean of per-seed mean returns
      - std_return: std of per-seed mean returns
    """
    wrapper = algo.as_stateful_wrapper(
        target_return=target_return,
        action_sampler=SoftmaxTransformerActionSampler(temperature=1.0),
    )

    per_seed_means = []
    all_actions = []

    for seed in range(n_eval_seeds):
        vec_env = _make_eval_env(env_id, seed=seed,
                                 full_action_space=full_action_space)
        seed_returns = []
        for _ in range(n_episodes):
            wrapper.reset()
            _, rams = vec_env.reset()
            obs = rams[0].astype(np.float32)
            episode_return = 0.0
            done = False
            reward = 0.0

            while not done:
                action = wrapper.predict(obs, reward)
                action = int(action)
                all_actions.append(action)
                _, rew, done_arr, _, rams = vec_env.step(np.array([action]))
                obs = rams[0].astype(np.float32)
                reward = float(rew[0])
                episode_return += reward
                done = done_arr[0]

            seed_returns.append(episode_return)
        vec_env.close()
        per_seed_means.append(float(np.mean(seed_returns)))

    action_counts = np.bincount(all_actions)
    total = len(all_actions)
    pct = action_counts / max(total, 1) * 100
    astr = ", ".join(f"{i}:{pct[i]:.1f}%" for i in range(len(action_counts)))
    n_total = n_eval_seeds * n_episodes
    print(f"    Actions: [{astr}]  (total={total}, {n_total} eps across {n_eval_seeds} seeds)")
    print(f"    Per-seed means: {[f'{m:.1f}' for m in per_seed_means]}")

    return {
        "eval/mean_return": float(np.mean(per_seed_means)),
        "eval/std_return": float(np.std(per_seed_means)),
    }


def _build_reward_scaler():
    """Clip rewards to [-1, 1] (standard for Atari)."""
    return d3rlpy.preprocessing.ClipRewardScaler(-1.0, 1.0)


def _set_return_stats(algo, episodes, gamma, reward_scaler):
    """Set the MC return normalization stats used by the AWR methods.

    Must match what the training pipeline sees after reward_scaler
    transforms the rewards.
    """
    all_mc_returns = []
    for ep in episodes:
        rewards = ep.rewards.squeeze()
        if reward_scaler is not None:
            rewards = reward_scaler.transform_numpy(rewards)
        T = len(rewards)
        rtg = np.zeros(T, dtype=np.float32)
        rtg[-1] = rewards[-1]
        for t in range(T - 2, -1, -1):
            rtg[t] = rewards[t] + gamma * rtg[t + 1]
        all_mc_returns.append(rtg)
    all_mc = np.concatenate(all_mc_returns)
    algo._impl.set_return_stats(float(np.mean(all_mc)), float(np.std(all_mc)))
    print(f"  Return normalization: mean={np.mean(all_mc):.1f}, "
          f"std={np.std(all_mc):.1f}")


# ============================================================================
# Algorithm factories
# ============================================================================

def _create_awr_gbrl(args, dataset, episodes, guidance_mode, bc_mode):
    """Shared builder for the GBRL methods (Split-RL, AWR, AWR+BC)."""
    config = AWRGBRLConfig(
        batch_size=args.batch_size,
        beta=args.beta,
        gamma=args.gbrl_gamma,
        tree_max_depth=args.tree_max_depth,
        tree_grow_policy=args.grow_policy,
        policy_optimizer_lr=args.policy_lr,
        value_optimizer_lr=args.value_lr,
        policy_lr_scheduler=args.policy_lr_scheduler,
        policy_lr_scheduler_total_iters=args.n_steps * args.gradient_steps,
        policy_stop_lr=args.policy_stop_lr,
        value_lr_scheduler=args.value_lr_scheduler,
        value_lr_scheduler_total_iters=args.n_steps * args.gradient_steps,
        gradient_steps=args.gradient_steps,
        entropy_coef=args.entropy_coef,
        guidance_mode=guidance_mode,
        bc_mode=bc_mode,
        bc_coef=args.bc_coef,
        normalize_advantage=args.normalize_advantage,
        normalize_returns=args.normalize_returns,
        reward_scaler=_build_reward_scaler(),
        **({"bc_target": args.bc_target} if bc_mode else {}),
    )
    algo = config.create(device=args.device)
    algo.build_with_dataset(dataset)
    _set_return_stats(algo, episodes, args.gbrl_gamma, config.reward_scaler)
    return algo


def create_awr_gbrl_splitrl(args, dataset, episodes):
    """AWR-GBRL + SPLIT-RL (our method)."""
    n_expert = sum(len(ep.observations) for ep in episodes if is_expert_episode(ep))
    n_total = sum(len(ep.observations) for ep in episodes)
    print(f"  Transition labels: expert {n_expert:,}, non-expert {n_total - n_expert:,}")
    return _create_awr_gbrl(args, dataset, episodes, guidance_mode=True, bc_mode=False)


def create_awr_gbrl_no_guidance(args, dataset, episodes):
    """AWR-GBRL without SPLIT-RL guidance."""
    return _create_awr_gbrl(args, dataset, episodes, guidance_mode=False, bc_mode=False)


def create_awr_gbrl_bc(args, dataset, episodes):
    """AWR-GBRL + BC (ablation: combined gradient, no SPLIT-RL separation)."""
    print(f"  BC target: {args.bc_target}")
    return _create_awr_gbrl(args, dataset, episodes, guidance_mode=False, bc_mode=True)


def create_discrete_cql(args, dataset, episodes):
    """Discrete CQL baseline (RAM observations).

    Config follows d3rlpy's official discrete_cql.py reproduction,
    adapted for RAM (no pixel scaler needed):
    - QR-DQN backbone (200 quantiles) as in the CQL paper
    - Adam with eps=1e-2/32 (from QR-DQN convention)
    - Reward clipping [-1, 1]
    """
    obs_scaler = _build_obs_scaler(args.obs_norm, episodes)
    config = d3rlpy.algos.DiscreteCQLConfig(
        learning_rate=args.learning_rate,
        optim_factory=d3rlpy.optimizers.AdamFactory(eps=1e-2 / 32),
        batch_size=args.batch_size,
        gamma=args.gamma,
        alpha=args.cql_alpha,
        q_func_factory=QRQFunctionFactory(n_quantiles=200),
        n_critics=args.n_critics,
        target_update_interval=args.target_update_interval,
        reward_scaler=_build_reward_scaler(),
        observation_scaler=obs_scaler,
    )
    algo = config.create(device=args.device)
    algo.build_with_dataset(dataset)
    return algo


def create_discrete_bcq(args, dataset, episodes):
    """Discrete BCQ baseline (RAM observations).

    Config follows d3rlpy's official discrete_bcq.py reproduction,
    adapted for RAM (no pixel scaler needed):
    - QR-DQN backbone (200 quantiles)
    - Adam with eps=1e-2/32
    - Reward clipping [-1, 1]
    - beta=0.01
    """
    obs_scaler = _build_obs_scaler(args.obs_norm, episodes)
    config = d3rlpy.algos.DiscreteBCQConfig(
        learning_rate=args.learning_rate,
        optim_factory=d3rlpy.optimizers.AdamFactory(eps=1e-2 / 32),
        batch_size=args.batch_size,
        gamma=args.gamma,
        q_func_factory=QRQFunctionFactory(n_quantiles=200),
        n_critics=args.n_critics,
        action_flexibility=args.bcq_action_flexibility,
        beta=0.01,
        target_update_interval=args.target_update_interval,
        reward_scaler=_build_reward_scaler(),
        observation_scaler=obs_scaler,
    )
    algo = config.create(device=args.device)
    algo.build_with_dataset(dataset)
    return algo


def create_discrete_dt(args, dataset, episodes):
    """Discrete Decision Transformer baseline.

    DT treats offline RL as sequence modelling: given a desired return-to-go,
    context of past (obs, act, reward) tuples, predict next action.

    Config follows d3rlpy's discrete_decision_transformer.py reproduction,
    adapted for RAM (vector encoder instead of pixel CNN).
    """
    max_timestep = max(ep.transition_count + 1 for ep in episodes)
    print(f"  max_timestep in dataset: {max_timestep}")

    # warmup / final tokens for LR scheduler
    context_size = args.dt_context_size
    batch_size = args.batch_size
    warmup_tokens = 512 * 20
    final_tokens = 2 * args.n_steps * context_size * 3

    obs_scaler = _build_obs_scaler(args.obs_norm, episodes)
    config = d3rlpy.algos.DiscreteDecisionTransformerConfig(
        batch_size=batch_size,
        context_size=context_size,
        learning_rate=args.learning_rate,
        activation_type="gelu",
        embed_activation_type="tanh",
        num_heads=args.dt_num_heads,
        num_layers=args.dt_num_layers,
        attn_dropout=args.dt_dropout,
        resid_dropout=args.dt_dropout,
        embed_dropout=args.dt_dropout,
        optim_factory=d3rlpy.optimizers.GPTAdamWFactory(
            betas=(0.9, 0.95),
            weight_decay=0.1,
            clip_grad_norm=1.0,
        ),
        warmup_tokens=warmup_tokens,
        final_tokens=final_tokens,
        max_timestep=max_timestep,
        position_encoding_type=d3rlpy.PositionEncodingType.GLOBAL,
        observation_scaler=obs_scaler,
    )
    algo = config.create(device=args.device)
    algo.build_with_dataset(dataset)
    return algo


def _create_awr_nn(args, dataset, episodes, bc_coef):
    """Shared builder for NN AWR variants (with or without BC)."""
    label = f"AWR+BC (bc_target={args.bc_target})" if bc_coef > 0 else "AWR"
    print(f"  NN {label}")

    obs_scaler = _build_obs_scaler(args.obs_norm, episodes)
    config = AWRNNConfig(
        batch_size=args.batch_size,
        policy_learning_rate=args.policy_learning_rate or args.learning_rate,
        value_learning_rate=args.value_learning_rate or args.learning_rate,
        gamma=args.gamma,
        beta=args.beta,
        max_weight=20.0,
        entropy_coef=args.entropy_coef,
        bc_coef=bc_coef,
        max_grad_norm=args.nn_max_grad_norm,
        normalize_advantage=args.normalize_advantage,
        normalize_returns=args.normalize_returns,
        value_gradient_steps=args.value_gradient_steps,
        policy_gradient_steps=args.policy_gradient_steps,
        reward_scaler=_build_reward_scaler(),
        observation_scaler=obs_scaler,
        **({"bc_target": args.bc_target} if bc_coef > 0 else {}),
    )
    algo = config.create(device=args.device)
    algo.build_with_dataset(dataset)
    _set_return_stats(algo, episodes, args.gamma, config.reward_scaler)
    return algo


def create_awr_nn(args, dataset, episodes):
    """Plain AWR with NN backbone (no BC). Counterpart to awr_gbrl."""
    return _create_awr_nn(args, dataset, episodes, bc_coef=0.0)


def create_awr_bc_nn(args, dataset, episodes):
    """AWR + BC with NN backbone. Counterpart to awr_gbrl_bc."""
    return _create_awr_nn(args, dataset, episodes, bc_coef=args.bc_coef)


ALGO_FACTORIES = {
    "awr_gbrl_splitrl": create_awr_gbrl_splitrl,
    "awr_gbrl": create_awr_gbrl_no_guidance,
    "awr_gbrl_bc": create_awr_gbrl_bc,
    "awr_nn": create_awr_nn,
    "awr_bc_nn": create_awr_bc_nn,
    "discrete_cql": create_discrete_cql,
    "discrete_bcq": create_discrete_bcq,
    "discrete_dt": create_discrete_dt,
}


# ============================================================================
# Training loop
# ============================================================================

def train(args):
    """Train one algorithm on one game/dataset size and evaluate it periodically."""
    run_name = f"{args.algo}_seed{args.seed}"

    resolve_batch_size(args)

    print("=" * 70)
    print(f"Baseline Evaluation: {run_name}")
    print("=" * 70)

    config_dict = OrderedDict(sorted(vars(args).items()))
    pprint(config_dict)

    d3rlpy.seed(args.seed)

    # ---- Dataset ----
    print("\n[1/4] Loading dataset...")
    # Mixed expert + random dataset written by scripts/generate_atari_ram_dataset.py
    npz_path = os.path.join(
        args.dataset_dir, f"{env_short_name(args.env)}_mixed.npz"
    )
    if not os.path.exists(npz_path):
        print(f"  ERROR: {npz_path} not found (run the 'generate' step first)")
        sys.exit(1)
    print(f"  Loading {npz_path}")
    episodes, all_returns = load_atari_ram_npz(npz_path)

    # Truncate dataset to --dataset_steps per category (expert + random)
    if args.dataset_steps is not None:
        episodes, all_returns = truncate_dataset(
            episodes, all_returns, args.dataset_steps
        )

    dataset = ReplayBuffer(
        InfiniteBuffer(),
        episodes=episodes,
    )

    # Detect action space size from dataset for eval env creation
    n_actions = int(max(ep.actions.max() for ep in episodes)) + 1
    full_action_space = (n_actions == 18)

    # ---- Algorithm ----
    print(f"\n[2/4] Creating {args.algo} algorithm...")
    factory = ALGO_FACTORIES[args.algo]
    algo = factory(args, dataset, episodes)

    # ---- W&B ----
    if args.wandb:
        import wandb
        wandb.init(
            project=args.project,
            entity=args.entity,
            group=args.group_name,
            name=run_name,
            config=config_dict,
        )

    # ---- Training ----
    print(f"\n[3/4] Training for {args.n_steps:,} steps "
          f"(eval every {args.eval_freq:,})...")
    print("-" * 70)

    best_mean_return = -float("inf")
    dataset_mean = float(np.mean(all_returns))

    expert_mean = float(np.mean([
        all_returns[i] for i in range(len(all_returns))
        if is_expert_episode(episodes[i])
    ])) if any(is_expert_episode(ep) for ep in episodes) else 0.0

    is_dt = args.algo == "discrete_dt"
    batch_size = args.batch_size

    for step in range(1, args.n_steps + 1):
        if is_dt:
            # DT uses trajectory chunks, not single transitions
            batch = dataset.sample_trajectory_batch(
                batch_size, length=args.dt_context_size
            )
        else:
            # Transition batches carry each episode's expert_label
            batch = dataset.sample_transition_batch(batch_size)
        metrics = algo.update(batch)

        # Logging
        if step % args.log_interval == 0 or step == 1:
            loss_str = " | ".join(
                f"{k}: {v:.4f}" for k, v in metrics.items()
                if isinstance(v, (int, float))
            )
            print(f"Step {step:>7,}/{args.n_steps:,} | {loss_str}")

            if args.wandb:
                import wandb
                log_dict = {f"train/{k}": v for k, v in metrics.items()}
                log_dict["train/step"] = step
                wandb.log(log_dict, step=step)

        # Eval
        if step % args.eval_freq == 0:
            if is_dt:
                eval_results = evaluate_ram_policy_dt(
                    algo, args.env, args.dt_target_return,
                    n_episodes=args.eval_episodes,
                    n_eval_seeds=args.n_eval_seeds,
                    full_action_space=full_action_space,
                )
            else:
                eval_results = evaluate_ram_policy(
                    algo, args.env, n_episodes=args.eval_episodes,
                    n_eval_seeds=args.n_eval_seeds,
                    full_action_space=full_action_space,
                )
            mean_ret = eval_results["eval/mean_return"]
            std_ret = eval_results["eval/std_return"]

            if mean_ret > best_mean_return:
                best_mean_return = mean_ret

            print(f"  -> Eval at step {step:,}: {mean_ret:.1f} +/- "
                  f"{std_ret:.1f} (best: {best_mean_return:.1f})")

            if args.wandb:
                import wandb
                eval_dict = dict(eval_results)
                eval_dict["eval/best_mean_return"] = best_mean_return
                eval_dict["eval/step"] = step
                wandb.log(eval_dict, step=step)

    print("-" * 70)
    print("Training complete!")
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"  Best mean return: {best_mean_return:.1f}")
    print(f"  Dataset mean:     {dataset_mean:.1f}")
    print(f"  Expert mean:      {expert_mean:.1f}")

    if args.wandb:
        import wandb
        wandb.summary["best_mean_return"] = best_mean_return
        wandb.summary["dataset_mean_return"] = dataset_mean
        wandb.summary["expert_mean_return"] = expert_mean
        wandb.finish()


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate offline RL baselines on Atari RAM"
    )
    parser.add_argument("--algo", type=str, required=True,
                        choices=list(ALGO_FACTORIES.keys()))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset_dir", type=str,
                        default="datasets/atari_ram")
    parser.add_argument("--dataset_steps", type=int, default=None,
                        help="Max transitions per category (expert AND random). "
                             "Truncates loaded dataset to this many steps each. "
                             "None = use full dataset. E.g., 250000 = 250K expert + 250K random.")
    parser.add_argument("--env", type=str,
                        default="QbertNoFrameskip-v4")
    parser.add_argument("--n_steps", type=int, default=100_000)
    parser.add_argument("--eval_freq", type=int, default=10_000)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--n_eval_seeds", type=int, default=5,
                        help="Number of eval envs with consecutive seeds (0..n-1)")
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")

    # NN baseline hyperparameters (used by CQL/BCQ/DT/AWR-NN)
    # CQL/BCQ defaults from d3rlpy discrete Atari reproduction
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Training batch size. Defaults to 1024 for GBRL algos and 32 for NN baselines.")
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n_critics", type=int, default=1)
    parser.add_argument("--target_update_interval", type=int, default=2000)
    parser.add_argument("--obs_norm", type=str, default="none",
                        choices=["none", "standard", "minmax"],
                        help="Observation normalization for NN baselines")

    # CQL-specific
    parser.add_argument("--cql_alpha", type=float, default=4.0,
                        help="CQL conservatism weight")

    # BCQ-specific
    parser.add_argument("--bcq_action_flexibility", type=float, default=0.3,
                        help="BCQ action flexibility threshold")

    # AWR+BC coefficient (shared by GBRL and NN variants)
    parser.add_argument("--bc_coef", type=float, default=1.0,
                        help="Weight for BC loss in AWR+BC ablation")
    parser.add_argument("--bc_target", type=str, default=None,
                        choices=["all", "expert", "masked"],
                        help="AWR+BC ablation (required for awr_bc_nn / awr_gbrl_bc): "
                             "'all' = AWR and BC on all samples, "
                             "'expert' = AWR on all samples, BC on expert samples, "
                             "'masked' = AWR on non-expert samples, BC on expert samples")

    # AWR NN multi-step update
    parser.add_argument("--value_gradient_steps", type=int, default=1,
                        help="AWR NN: value gradient steps per outer step")
    parser.add_argument("--policy_gradient_steps", type=int, default=1,
                        help="AWR NN: policy gradient steps per outer step")

    # AWR NN separate learning rates
    parser.add_argument("--policy_learning_rate", type=float, default=None,
                        help="AWR NN policy LR (defaults to --learning_rate if None)")
    parser.add_argument("--value_learning_rate", type=float, default=None,
                        help="AWR NN value LR (defaults to --learning_rate if None)")
    parser.add_argument("--nn_max_grad_norm", type=float, default=0.9,
                        help="AWR NN max gradient norm")

    # GBRL-specific
    parser.add_argument("--gradient_steps", type=int, default=1,
                        help="GBRL trees to fit per training step (each recomputes a fresh forward pass)")
    parser.add_argument("--policy_lr", type=float, default=0.05,
                        help="GBRL policy learning rate")
    parser.add_argument("--value_lr", type=float, default=0.01,
                        help="GBRL value function learning rate")
    parser.add_argument("--policy_lr_scheduler", type=str, default="Linear",
                        choices=["Const", "Linear"],
                        help="GBRL policy LR scheduler")
    parser.add_argument("--policy_stop_lr", type=float, default=None,
                        help="GBRL policy LR final value for Linear scheduler")
    parser.add_argument("--value_lr_scheduler", type=str, default="Const",
                        choices=["Const", "Linear"],
                        help="GBRL value LR scheduler")
    parser.add_argument("--gbrl_gamma", type=float, default=0.993,
                        help="GBRL discount factor")
    parser.add_argument("--beta", type=float, default=0.5,
                        help="GBRL AWR temperature")
    parser.add_argument("--tree_max_depth", type=int, default=5,
                        help="GBRL tree max depth")
    parser.add_argument("--grow_policy", type=str, default="oblivious",
                        choices=["oblivious", "greedy"],
                        help="GBRL tree grow policy")
    parser.add_argument("--entropy_coef", type=float, default=0.01,
                        help="GBRL entropy coefficient")
    parser.add_argument("--normalize_advantage", type=str2bool, default=True,
                        help="AWR (GBRL and NN): standardize advantages")
    parser.add_argument("--normalize_returns", type=str2bool, default=True,
                        help="AWR (GBRL and NN): normalize MC returns")

    # DT-specific
    parser.add_argument("--dt_context_size", type=int, default=30,
                        help="DT context window length")
    parser.add_argument("--dt_num_heads", type=int, default=4,
                        help="DT number of attention heads")
    parser.add_argument("--dt_num_layers", type=int, default=3,
                        help="DT number of transformer layers")
    parser.add_argument("--dt_dropout", type=float, default=0.1,
                        help="DT attention/residual/embed dropout")
    parser.add_argument("--dt_target_return", type=float, default=1450.0,
                        help="DT target return-to-go for evaluation")

    # W&B
    parser.add_argument("--wandb", type=str2bool, default=False)
    parser.add_argument("--project", type=str, default="d3rlpy-gbrl")
    parser.add_argument("--entity", type=str, default=None)
    parser.add_argument("--group_name", type=str, default=None)

    args = parser.parse_args()
    if args.algo in ("awr_bc_nn", "awr_gbrl_bc") and args.bc_target is None:
        parser.error(f"--bc_target is required for --algo {args.algo}")
    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
