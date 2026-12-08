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

"""Generate Atari RAM datasets from a pre-trained pixel-based expert.

The expert source (SB3 PPO or CleanRL IMPALA-Net) is determined by the
environment (see GAME_CONFIG).

A pre-trained expert plays the pixel Atari env while the 128-byte RAM is
recorded at every step as the observation, together with action, reward and
termination. The same is done with a random policy. The Atari envs run in a
separate CPU-only process (ale_subprocess/worker.py), so ALE is never loaded
into this process, which runs the expert on CUDA.

Saves per-env files:
  {output_dir}/{env_short}_expert.npz
  {output_dir}/{env_short}_random.npz
  {output_dir}/{env_short}_mixed.npz    (combined, with labels)

Usage:
  # Generate dataset (expert source auto-detected):
  python scripts/generate_atari_ram_dataset.py --env MsPacmanNoFrameskip-v4
  python scripts/generate_atari_ram_dataset.py --env AmidarNoFrameskip-v4

  # Games without a downloadable expert need a local SB3 PPO checkpoint
  # (see "Expert checkpoints" in the README):
  python scripts/generate_atari_ram_dataset.py --env QbertNoFrameskip-v4 \
      --expert_path /path/to/ppo-QbertNoFrameskip-v4.zip

  # Quick test (5K expert + 5K random transitions):
  python scripts/generate_atari_ram_dataset.py --env MsPacmanNoFrameskip-v4 --dataset_steps 5000
"""

import argparse
import gc
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

# Disable cuDNN to avoid CUDNN_STATUS_NOT_INITIALIZED on some machines.
# Conv2d falls back to a non-cuDNN implementation which is fine for inference.
torch.backends.cudnn.enabled = False

import torch.nn as nn
import torch.nn.functional as F

from stable_baselines3 import PPO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ale_subprocess import AtariSubprocVecEnv


# ============================================================================
# Game configuration — expert source is determined by environment
# ============================================================================

# Each entry: "source" → "sb3" or "cleanrl"
# SB3 games with hf_repo and hf_filename are downloaded automatically.
# SB3 games without them need a local checkpoint passed via --expert_path;
# the README ("Expert checkpoints") describes the checkpoints used in the paper.
# CleanRL games derive the HF repo from the game name automatically.
GAME_CONFIG = {
    # SB3 PPO experts (local checkpoint, --expert_path)
    "QbertNoFrameskip-v4": {"source": "sb3"},
    "SeaquestNoFrameskip-v4": {"source": "sb3"},
    "PongNoFrameskip-v4": {"source": "sb3"},
    "SpaceInvadersNoFrameskip-v4": {"source": "sb3"},
    # SB3 PPO experts (HuggingFace)
    "MsPacmanNoFrameskip-v4": {
        "source": "sb3",
        "hf_repo": "sb3/ppo-MsPacmanNoFrameskip-v4",
        "hf_filename": "ppo-MsPacmanNoFrameskip-v4.zip",
    },
    # CleanRL IMPALA-Net experts (HuggingFace)
    "AlienNoFrameskip-v4": {"source": "cleanrl", "game_name": "Alien"},
    "FrostbiteNoFrameskip-v4": {"source": "cleanrl", "game_name": "Frostbite"},
    "GravitarNoFrameskip-v4": {"source": "cleanrl", "game_name": "Gravitar"},
    "KungFuMasterNoFrameskip-v4": {"source": "cleanrl", "game_name": "KungFuMaster"},
    "AmidarNoFrameskip-v4": {"source": "cleanrl", "game_name": "Amidar"},
    "BankHeistNoFrameskip-v4": {"source": "cleanrl", "game_name": "BankHeist"},
}


def _cleanrl_hf_repo(game_name: str) -> str:
    """Derive HuggingFace repo ID for a CleanRL IMPALA model."""
    return f"cleanrl/{game_name}-v5-ppo_atari_envpool_async_jax_scan_impalanet_machado-seed1"

_CLEANRL_HF_FILENAME = "ppo_atari_envpool_async_jax_scan_impalanet_machado.cleanrl_model"


# ============================================================================
# Helpers
# ============================================================================

def env_short_name(env_id: str) -> str:
    """QbertNoFrameskip-v4 → qbert"""
    name = env_id.split("/")[-1]  # handle ALE/ prefix
    for suffix in ["NoFrameskip-v4", "NoFrameskip-v5", "-v4", "-v5", "-v0"]:
        name = name.replace(suffix, "")
    return name.lower()


def download_sb3_model(hf_repo: str, hf_filename: str) -> str:
    """Download an SB3 model from HuggingFace Hub and return the local path."""
    from huggingface_sb3 import load_from_hub
    return str(load_from_hub(repo_id=hf_repo, filename=hf_filename))


def make_pixel_env(env_id: str, seed: int = 0):
    """Create the pixel-based env that SB3's CnnPolicy expects.

    Same wrappers as SB3's make_atari_env + VecFrameStack(n_stack=4), run in
    the ALE worker process.

    Reward clipping and life-loss termination are disabled so that the
    dataset holds true game rewards and full-game episodes. The pixel input
    to the expert is unchanged.
    """
    return AtariSubprocVecEnv(
        env_id, n_envs=1, seed=seed, preprocessing="sb3",
        wrapper_kwargs=dict(
            terminal_on_life_loss=False,  # full game episodes, not per-life
            clip_reward=False,            # true game rewards, not {-1,0,+1}
        ),
        n_stack=4,
    )


# ============================================================================
# CleanRL IMPALA-Net (JAX → PyTorch)
# ============================================================================

def _same_padding(input_size, kernel_size, stride):
    out_size = (input_size + stride - 1) // stride
    pad_total = max(0, (out_size - 1) * stride + kernel_size - input_size)
    return pad_total // 2, pad_total - pad_total // 2


class _ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        out = F.relu(x)
        out = self.conv0(out)
        out = F.relu(out)
        out = self.conv1(out)
        return out + x


class _ConvSequence(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.res0 = _ResidualBlock(out_channels)
        self.res1 = _ResidualBlock(out_channels)

    def forward(self, x):
        x = self.conv(x)
        h, w = x.shape[2], x.shape[3]
        pb_h, pa_h = _same_padding(h, 3, 2)
        pb_w, pa_w = _same_padding(w, 3, 2)
        x = F.pad(x, (pb_w, pa_w, pb_h, pa_h))
        x = F.max_pool2d(x, 3, 2)
        x = self.res0(x)
        x = self.res1(x)
        return x


class IMPALANet(nn.Module):
    """PyTorch IMPALA-Net matching CleanRL's Flax ppo_atari_envpool_async_jax_scan_impalanet_machado."""
    def __init__(self, n_actions=18, channels=(16, 32, 32)):
        super().__init__()
        in_ch = 4
        self.convseqs = nn.ModuleList()
        for ch in channels:
            self.convseqs.append(_ConvSequence(in_ch, ch))
            in_ch = ch
        self.fc = nn.Linear(3872, 256)
        self.actor = nn.Linear(256, n_actions)

    def features(self, x):
        x = x.float() / 255.0
        for convseq in self.convseqs:
            x = convseq(x)
        x = F.relu(x)
        x = x.permute(0, 2, 3, 1)  # NCHW → NHWC (match JAX flatten order)
        x = x.reshape(x.shape[0], -1)
        x = F.relu(self.fc(x))
        return x

    def forward(self, x):
        return self.actor(self.features(x))

    @torch.no_grad()
    def get_action(self, x):
        return self.forward(x).argmax(-1)


def load_cleanrl_model(model_path, device='cuda'):
    """Load CleanRL Flax IMPALA model and convert to PyTorch."""
    import flax.serialization
    with open(model_path, 'rb') as f:
        data = f.read()
    params = flax.serialization.from_bytes(None, data)

    actor_params = params['1']['1']['params']
    n_actions = np.array(actor_params['Dense_0']['bias']).shape[0]
    net_params = params['1']['0']['params']

    model = IMPALANet(n_actions=n_actions)

    for i, seq_name in enumerate(['ConvSequence_0', 'ConvSequence_1', 'ConvSequence_2']):
        seq = net_params[seq_name]
        convseq = model.convseqs[i]
        k = np.array(seq['Conv_0']['kernel'])
        convseq.conv.weight.data = torch.from_numpy(k.transpose(3, 2, 0, 1).copy())
        convseq.conv.bias.data = torch.from_numpy(np.array(seq['Conv_0']['bias']).copy())
        for j, rb_name in enumerate(['ResidualBlock_0', 'ResidualBlock_1']):
            rb = seq[rb_name]
            res = convseq.res0 if j == 0 else convseq.res1
            for c_idx, conv_name in enumerate(['Conv_0', 'Conv_1']):
                k = np.array(rb[conv_name]['kernel'])
                b = np.array(rb[conv_name]['bias'])
                conv = res.conv0 if c_idx == 0 else res.conv1
                conv.weight.data = torch.from_numpy(k.transpose(3, 2, 0, 1).copy())
                conv.bias.data = torch.from_numpy(b.copy())

    k = np.array(net_params['Dense_0']['kernel'])
    model.fc.weight.data = torch.from_numpy(k.T.copy())
    model.fc.bias.data = torch.from_numpy(np.array(net_params['Dense_0']['bias']).copy())
    k = np.array(actor_params['Dense_0']['kernel'])
    model.actor.weight.data = torch.from_numpy(k.T.copy())
    model.actor.bias.data = torch.from_numpy(np.array(actor_params['Dense_0']['bias']).copy())

    model = model.to(device).eval()
    print(f"  Loaded IMPALA-Net: {sum(p.numel() for p in model.parameters()):,} params, {n_actions} actions")
    return model


def make_cleanrl_env(env_id: str, seed: int = 0):
    """Create Atari env for CleanRL IMPALA-Net collection.

    Uses full_action_space=True (18 actions) and Machado protocol
    to match the CleanRL IMPALA training setup. Runs in the ALE worker process.
    """
    return AtariSubprocVecEnv(
        env_id, n_envs=1, seed=seed, preprocessing="gymnasium",
        env_kwargs=dict(full_action_space=True),
        wrapper_kwargs=dict(
            noop_max=30,
            frame_skip=4,
            screen_size=84,
            terminal_on_life_loss=False,
            grayscale_obs=True,
            grayscale_newaxis=False,
            scale_obs=False,
        ),
    )


def collect_episodes_cleanrl(
    env,
    min_steps: int,
    model: Optional[IMPALANet] = None,
    device: str = 'cuda',
) -> List[Dict]:
    """Collect episodes from a gymnasium-preprocessed env (CleanRL-style)."""
    policy_name = "expert" if model is not None else "random"
    episodes: List[Dict] = []
    obs, rams = env.reset()

    current_ram_obs = [rams[0].astype(np.float32)]
    current_actions: List[int] = []
    current_rewards: List[float] = []
    total_steps = 0
    t0 = time.time()

    print(f"  Collecting {policy_name} episodes (target: {min_steps:,} steps)...")

    while total_steps < min_steps:
        if model is not None:
            obs_t = torch.from_numpy(obs).to(device)
            actions = [model.get_action(obs_t).item()]
        else:
            actions = None  # sampled from the env's action space in the worker

        # Finished episodes are reset in the worker (obs/rams are of the new episode)
        obs, reward, done, actions, rams = env.step(actions)
        total_steps += 1
        current_actions.append(int(actions[0]))
        current_rewards.append(float(reward[0]))

        if done[0]:
            episodes.append({
                "observations": np.array(current_ram_obs, dtype=np.float32),
                "actions": np.array(current_actions, dtype=np.int64),
                "rewards": np.array(current_rewards, dtype=np.float32),
                "terminated": True,
            })
            if len(episodes) % 10 == 0:
                elapsed = time.time() - t0
                rate = total_steps / elapsed if elapsed > 0 else 0
                remaining = max(0, min_steps - total_steps) / max(rate, 1)
                ep_return = sum(current_rewards)
                print(f"    [{len(episodes)} eps, {total_steps:,}/{min_steps:,} steps] "
                      f"last_return={ep_return:.0f}  "
                      f"rate={rate:.0f} steps/s  "
                      f"ETA={remaining:.0f}s")
            current_ram_obs = [rams[0].astype(np.float32)]
            current_actions = []
            current_rewards = []
        else:
            current_ram_obs.append(rams[0].astype(np.float32))

    elapsed = time.time() - t0
    returns = [float(np.sum(ep["rewards"])) for ep in episodes]
    if len(returns) == 0:
        print(f"    Done: 0 complete episodes, {total_steps:,} steps in {elapsed:.0f}s")
        if len(current_actions) > 0:
            print(f"    Including 1 truncated episode ({len(current_actions)} steps)")
            # Drop the observation after the last action (one obs per action)
            T = len(current_actions)
            episodes.append({
                "observations": np.array(current_ram_obs[:T], dtype=np.float32),
                "actions": np.array(current_actions, dtype=np.int64),
                "rewards": np.array(current_rewards, dtype=np.float32),
                "terminated": False,
            })
    else:
        print(f"    Done: {len(episodes)} episodes, {total_steps:,} steps in {elapsed:.0f}s "
              f"({total_steps/elapsed:.0f} steps/s)")
        print(f"    Returns: mean={np.mean(returns):.1f} +/- {np.std(returns):.1f} "
              f"[{np.min(returns):.0f}, {np.max(returns):.0f}]")

    return episodes


# ============================================================================
# Episode collection (SB3 PPO expert)
# ============================================================================

def collect_episodes(
    vec_env,
    min_steps: int,
    model: Optional[PPO] = None,
) -> List[Dict]:
    """Collect episodes until we have >= min_steps transitions.

    If model is None, uses a random policy.

    Returns:
        episodes: list of dicts with observations, actions, rewards, terminated
    """
    policy_name = "expert" if model is not None else "random"
    episodes: List[Dict] = []
    obs, rams = vec_env.reset()

    current_ram_obs = [rams[0].astype(np.float32)]
    current_actions: List[int] = []
    current_rewards: List[float] = []

    total_steps = 0
    t0 = time.time()

    print(f"  Collecting {policy_name} episodes (target: {min_steps:,} steps)...")

    while total_steps < min_steps:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = None  # sampled from the env's action space in the worker

        obs, reward, done, action, rams = vec_env.step(action)
        total_steps += 1

        current_actions.append(int(action[0]))
        current_rewards.append(float(reward[0]))

        if done[0]:
            episodes.append({
                "observations": np.array(current_ram_obs, dtype=np.float32),
                "actions": np.array(current_actions, dtype=np.int64),
                "rewards": np.array(current_rewards, dtype=np.float32),
                "terminated": True,
            })

            if len(episodes) % 50 == 0:
                elapsed = time.time() - t0
                rate = total_steps / elapsed
                remaining = max(0, min_steps - total_steps) / rate
                ep_return = sum(current_rewards)
                print(f"    [{len(episodes)} eps, {total_steps:,}/{min_steps:,} steps] "
                      f"last_return={ep_return:.0f}  "
                      f"rate={rate:.0f} steps/s  "
                      f"ETA={remaining:.0f}s")

            # obs/rams already belong to the next episode (reset in the worker)
            current_ram_obs = [rams[0].astype(np.float32)]
            current_actions = []
            current_rewards = []
        else:
            current_ram_obs.append(rams[0].astype(np.float32))

    elapsed = time.time() - t0
    returns = [float(np.sum(ep["rewards"])) for ep in episodes]
    if len(returns) == 0:
        print(f"    Done: 0 complete episodes, {total_steps:,} steps in {elapsed:.0f}s")
        if len(current_actions) > 0:
            print(f"    Including 1 truncated episode ({len(current_actions)} steps)")
            # Drop the observation after the last action (one obs per action)
            T = len(current_actions)
            episodes.append({
                "observations": np.array(current_ram_obs[:T], dtype=np.float32),
                "actions": np.array(current_actions, dtype=np.int64),
                "rewards": np.array(current_rewards, dtype=np.float32),
                "terminated": False,
            })
    else:
        print(f"    Done: {len(episodes)} episodes, {total_steps:,} steps in {elapsed:.0f}s "
              f"({total_steps/elapsed:.0f} steps/s)")
        print(f"    Returns: {np.mean(returns):.1f} +/- {np.std(returns):.1f} "
              f"[{np.min(returns):.0f}, {np.max(returns):.0f}]")

    return episodes


# ============================================================================
# .npz save / load
# ============================================================================

def episodes_to_flat(episodes: List[Dict]) -> Dict[str, np.ndarray]:
    """Flatten episode list into arrays suitable for .npz."""
    all_obs = []
    all_acts = []
    all_rews = []
    boundaries = []
    ep_returns = []
    offset = 0

    for ep in episodes:
        T = len(ep["actions"])
        all_obs.append(ep["observations"])  # (T, 128)
        all_acts.append(ep["actions"])       # (T,)
        all_rews.append(ep["rewards"])       # (T,)
        offset += T
        boundaries.append(offset)
        ep_returns.append(float(np.sum(ep["rewards"])))

    data = {
        "observations": np.concatenate(all_obs, axis=0).astype(np.float32),
        "actions": np.concatenate(all_acts, axis=0).astype(np.int64),
        "rewards": np.concatenate(all_rews, axis=0).astype(np.float32),
        "episode_terminals": np.array(boundaries, dtype=np.int64),
        "episode_returns": np.array(ep_returns, dtype=np.float32),
    }
    return data


def save_npz(path: str, data: Dict[str, np.ndarray]):
    """Save dataset arrays to compressed .npz."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **data)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    n_steps = len(data["actions"])
    n_eps = len(data["episode_returns"])
    print(f"  Saved {path}")
    print(f"    {n_eps} episodes, {n_steps:,} transitions, {size_mb:.1f} MB")


def load_npz(path: str) -> Dict[str, np.ndarray]:
    """Load dataset arrays from .npz."""
    data = np.load(path)
    return {k: data[k] for k in data.keys()}


def dataset_paths(output_dir: str, env_short: str) -> Dict[str, str]:
    """Return expert/random/mixed dataset paths."""
    return {
        "expert": os.path.join(output_dir, f"{env_short}_expert.npz"),
        "random": os.path.join(output_dir, f"{env_short}_random.npz"),
        "mixed": os.path.join(output_dir, f"{env_short}_mixed.npz"),
    }


def build_mixed_dataset(output_dir: str, env_short: str):
    """Combine expert + random .npz files into a single mixed dataset with labels."""
    paths = dataset_paths(output_dir, env_short)
    expert_path = paths["expert"]
    random_path = paths["random"]
    mixed_path = paths["mixed"]

    if not os.path.exists(expert_path) or not os.path.exists(random_path):
        print(f"  Cannot build mixed dataset: need both {expert_path} and {random_path}")
        return

    expert = load_npz(expert_path)
    random_ = load_npz(random_path)

    n_expert_eps = len(expert["episode_returns"])
    n_random_eps = len(random_["episode_returns"])
    expert_offset = len(expert["actions"])

    print("\n  Building mixed dataset...")
    print(f"    Expert: {n_expert_eps} eps, {len(expert['actions']):,} steps, "
          f"mean_return={expert['episode_returns'].mean():.1f}")
    print(f"    Random: {n_random_eps} eps, {len(random_['actions']):,} steps, "
          f"mean_return={random_['episode_returns'].mean():.1f}")

    # Build mixed dict, concatenating one field at a time and freeing
    # source arrays to keep peak memory low.
    mixed = {
        "episode_labels": np.array(
            [1] * n_expert_eps + [0] * n_random_eps, dtype=np.int32
        ),
        "n_expert": np.array(n_expert_eps, dtype=np.int32),
        "n_random": np.array(n_random_eps, dtype=np.int32),
    }
    for key in list(expert.keys()):
        if key == "episode_terminals":
            mixed[key] = np.concatenate([
                expert[key], random_[key] + expert_offset,
            ], axis=0)
        else:
            mixed[key] = np.concatenate([expert[key], random_[key]], axis=0)
        del expert[key], random_[key]
    del expert, random_
    gc.collect()

    save_npz(mixed_path, mixed)
    del mixed; gc.collect()


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Atari RAM dataset from a pre-trained pixel-based expert"
    )
    parser.add_argument("--env", type=str, default="QbertNoFrameskip-v4",
                        help="Atari env ID (expert source auto-detected from GAME_CONFIG)")

    parser.add_argument("--dataset_steps", type=int, default=250_000,
                        help="Transitions to collect per category (expert AND random, 50/50 split). "
                             "Total dataset = 2 * dataset_steps. Default: 250K each = 500K total "
                             "(the paper's 'Full' dataset).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="datasets/atari_ram")
    parser.add_argument("--expert_path", type=str, default=None,
                        help="Local SB3 PPO checkpoint (.zip) for the expert. Required "
                             "for SB3 games without a downloadable expert; overrides "
                             "the download otherwise.")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for the expert model")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.env not in GAME_CONFIG:
        print(f"ERROR: Unknown env '{args.env}'. Supported envs:")
        for env_id, cfg in GAME_CONFIG.items():
            print(f"  {env_id}  ({cfg['source']})")
        sys.exit(1)

    config = GAME_CONFIG[args.env]
    source = config["source"]
    if args.expert_path is not None and source != "sb3":
        print(f"ERROR: --expert_path is only supported for SB3 PPO experts, "
              f"but {args.env} uses a {source} expert.")
        sys.exit(1)
    if source == "sb3" and "hf_repo" not in config and args.expert_path is None:
        print(f"ERROR: {args.env} has no downloadable expert. Pass a local SB3 PPO "
              f"checkpoint with --expert_path (see \"Expert checkpoints\" in the README).")
        sys.exit(1)

    np.random.seed(args.seed)
    short = env_short_name(args.env)

    print("=" * 70)
    print("Atari RAM Dataset Generator")
    print("=" * 70)
    print(f"  Environment:       {args.env} ({short})")
    print(f"  Expert source:     {source}")
    if source == "sb3" and args.expert_path is not None:
        print(f"  Expert checkpoint: {args.expert_path}")
    elif source == "sb3":
        print(f"  HF model:          {config['hf_repo']}")
    else:
        print(f"  HF model:          {_cleanrl_hf_repo(config['game_name'])}")
    print(f"  Expert steps:      {args.dataset_steps:,}")
    print(f"  Random steps:      {args.dataset_steps:,}")
    print(f"  Output dir:        {args.output_dir}")

    # ---- Estimate time ----
    # Rough rates: ~200 steps/s expert (CNN inference), ~1000 steps/s random
    expert_est = args.dataset_steps / 200
    random_est = args.dataset_steps / 1000
    total_est = expert_est + random_est
    # Rough disk estimate: RAM-only ~0.55 KB/transition compressed.
    disk_est = 2 * args.dataset_steps * 0.00055
    print(f"  Estimated time:    ~{total_est/60:.0f} min "
          f"(expert ~{expert_est/60:.0f} min, random ~{random_est/60:.0f} min)")
    print(f"  Estimated disk:    ~{disk_est:.0f} MB (compressed)")
    print()

    paths = dataset_paths(args.output_dir, short)

    print("  Output files:")
    print(f"    {paths['expert']}")
    print(f"    {paths['random']}")
    print(f"    {paths['mixed']}  (combined, with labels)")
    print()

    # ---- Expert collection (deterministic expert actions) ----
    if source == "sb3":
        if args.expert_path is not None:
            print(f"[1/3] Loading SB3 PPO model from {args.expert_path}...")
            model_path = args.expert_path
        else:
            print(f"[1/3] Downloading SB3 PPO model from {config['hf_repo']}...")
            model_path = download_sb3_model(config["hf_repo"], config["hf_filename"])
        custom_objects = {
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.0,
        }
        model = PPO.load(model_path, custom_objects=custom_objects, device=args.device)
        print(f"  Model loaded (device: {model.device})")

        print("\n[2/3] Collecting expert data (SB3 PPO)...")
        vec_env = make_pixel_env(args.env, seed=args.seed)
        expert_eps = collect_episodes(vec_env, args.dataset_steps, model=model)
        vec_env.close()

    else:
        from huggingface_hub import hf_hub_download
        repo_id = _cleanrl_hf_repo(config["game_name"])
        print(f"[1/3] Downloading CleanRL IMPALA model from {repo_id}...")
        model_path = hf_hub_download(repo_id=repo_id, filename=_CLEANRL_HF_FILENAME)
        model = load_cleanrl_model(model_path, device=args.device)

        print("\n[2/3] Collecting expert data (CleanRL IMPALA-Net)...")
        env = make_cleanrl_env(args.env, seed=args.seed)
        expert_eps = collect_episodes_cleanrl(
            env, args.dataset_steps,
            model=model,
            device=args.device,
        )
        env.close()

    save_npz(paths["expert"], episodes_to_flat(expert_eps))
    del expert_eps; gc.collect()

    # ---- Random collection ----
    print("\n[3/3] Collecting random data...")
    if source == "sb3":
        vec_env = make_pixel_env(args.env, seed=args.seed + 1000)
        random_eps = collect_episodes(vec_env, args.dataset_steps, model=None)
        vec_env.close()
    else:
        env = make_cleanrl_env(args.env, seed=args.seed + 1000)
        random_eps = collect_episodes_cleanrl(
            env, args.dataset_steps,
            model=None,
            device=args.device,
        )
        env.close()

    save_npz(paths["random"], episodes_to_flat(random_eps))
    del random_eps; gc.collect()

    # ---- Build mixed dataset ----
    build_mixed_dataset(args.output_dir, short)

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"  Files in {args.output_dir}/:")
    for fname in sorted(os.listdir(args.output_dir)):
        if fname.startswith(short):
            fpath = os.path.join(args.output_dir, fname)
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            print(f"    {fname}  ({size_mb:.1f} MB)")
    print("\n  To train SPLIT-RL:")
    print(f"    bash ../experiments/run_offline_rl.sh train {args.env}")
    print()


if __name__ == "__main__":
    main()
