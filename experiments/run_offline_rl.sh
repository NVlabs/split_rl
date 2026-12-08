#!/usr/bin/env bash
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

# ============================================================================
# Split-RL: Offline RL Experiments (Atari RAM)
#
# Usage:
#   cd offline_rl/
#   bash ../experiments/run_offline_rl.sh [step] [game] [seed]
#
# Steps:
#   generate: Generate Atari RAM datasets (expert + random)
#   train: Train Split-RL on mixture dataset (all dataset sizes)
#   baselines: Train baselines (CQL, BCQ, DT, AWR-NN, AWR-GBRL)
#   ablation: Train AWR+BC target ablation (all/expert/masked for NN + GBT)
#   all: Run generate + train + baselines + ablation
#
# Examples:
#   bash ../experiments/run_offline_rl.sh generate QbertNoFrameskip-v4
#   bash ../experiments/run_offline_rl.sh train QbertNoFrameskip-v4 0
#   bash ../experiments/run_offline_rl.sh baselines QbertNoFrameskip-v4 0
#   bash ../experiments/run_offline_rl.sh ablation QbertNoFrameskip-v4 0
#   bash ../experiments/run_offline_rl.sh all
# ============================================================================
set -euo pipefail

STEP=${1:-all}
GAME=${2:-all}
SEED=${3:-0}
DEVICE=${DEVICE:-cuda}
DATASET_DIR=${DATASET_DIR:-datasets/atari_ram}
# Folder with local SB3 PPO expert checkpoints, named ppo-<game>.zip
# (e.g. ppo-QbertNoFrameskip-v4.zip). Needed for Qbert, Seaquest, Pong and
# SpaceInvaders, which have no downloadable expert; see "Expert checkpoints"
# in the README.
EXPERT_DIR=${EXPERT_DIR:-}

# All 11 Atari RAM games used in the offline RL experiments
ALL_GAMES=(
    "QbertNoFrameskip-v4"
    "SeaquestNoFrameskip-v4"
    "PongNoFrameskip-v4"
    "SpaceInvadersNoFrameskip-v4"
    "AlienNoFrameskip-v4"
    "MsPacmanNoFrameskip-v4"
    "GravitarNoFrameskip-v4"
    "KungFuMasterNoFrameskip-v4"
    "FrostbiteNoFrameskip-v4"
    "AmidarNoFrameskip-v4"
    "BankHeistNoFrameskip-v4"
)

# Expert model sources are auto-detected by generate_atari_ram_dataset.py
# based on the game's GAME_CONFIG dict (sb3 or cleanrl).

# Dataset sizes (per-source transitions; total mixed dataset = 2x this value)
DATASET_SIZES=(5000 10000 25000 50000 100000)
CONFIG_FILE="config/atari.yaml"

# YAML → CLI args helper
yaml_to_args() {
    local yaml_file=$1 section=$2
    python -c "
import yaml
with open('${yaml_file}') as f:
    cfg = yaml.safe_load(f)
section = cfg.get('${section}', {})
skip = {'algo_type'}
for k, v in section.items():
    if k in skip:
        continue
    if isinstance(v, bool):
        v = str(v)
    print(f'--{k} {v}')
" | tr '\n' ' '
}

get_games() {
    if [[ "$GAME" == "all" ]]; then
        echo "${ALL_GAMES[@]}"
    else
        echo "$GAME"
    fi
}

generate_dataset() {
    local game=$1
    local expert_args=()
    if [[ -n "$EXPERT_DIR" && -f "$EXPERT_DIR/ppo-${game}.zip" ]]; then
        expert_args=(--expert_path "$EXPERT_DIR/ppo-${game}.zip")
    fi
    echo "==> Generating Atari RAM dataset: $game"
    python scripts/generate_atari_ram_dataset.py \
        --env "$game" \
        --output_dir "$DATASET_DIR" \
        ${expert_args[@]+"${expert_args[@]}"}
}

train_baseline_algo() {
    local algo=$1 game=$2 seed=$3
    local algo_args
    algo_args=$(yaml_to_args "$CONFIG_FILE" "$algo")

    # Per dataset size
    for ds in "${DATASET_SIZES[@]}"; do
        local total=$((ds * 2))
        echo "    -> $algo dataset_steps=${ds} (${total} total)"
        python examples/eval_baselines_atari_ram.py \
            --algo "$algo" --env "$game" --seed "$seed" \
            --dataset_dir "$DATASET_DIR" \
            --dataset_steps "$ds" \
            --device "$DEVICE" \
            $algo_args
    done

    # Full dataset (no truncation)
    echo "    -> $algo Full dataset"
    python examples/eval_baselines_atari_ram.py \
        --algo "$algo" --env "$game" --seed "$seed" \
        --dataset_dir "$DATASET_DIR" \
        --device "$DEVICE" \
        $algo_args
}

train_baselines() {
    local game=$1 seed=$2
    echo "==> Baselines: $game seed=$seed"

    train_baseline_algo discrete_cql "$game" "$seed"
    train_baseline_algo discrete_bcq "$game" "$seed"
    train_baseline_algo discrete_dt "$game" "$seed"
    train_baseline_algo awr_nn "$game" "$seed"
    train_baseline_algo awr_gbrl "$game" "$seed"
}

train_ablation() {
    local game=$1 seed=$2
    echo "==> BC target ablation: $game seed=$seed (Full dataset only)"

    local nn_args
    nn_args=$(yaml_to_args "$CONFIG_FILE" "awr_bc_nn")
    local gbrl_args
    gbrl_args=$(yaml_to_args "$CONFIG_FILE" "awr_gbrl_bc")

    # AWR+BC (NN): all / expert / masked
    for bc_mode in all expert masked; do
        echo "    -> awr_bc_nn bc_target=$bc_mode"
        python examples/eval_baselines_atari_ram.py \
            --algo awr_bc_nn --env "$game" --seed "$seed" \
            --dataset_dir "$DATASET_DIR" \
            --bc_target "$bc_mode" \
            --device "$DEVICE" \
            $nn_args
    done

    # AWR+BC (GBRL): all / expert / masked
    for bc_mode in all expert masked; do
        echo "    -> awr_gbrl_bc bc_target=$bc_mode"
        python examples/eval_baselines_atari_ram.py \
            --algo awr_gbrl_bc --env "$game" --seed "$seed" \
            --dataset_dir "$DATASET_DIR" \
            --bc_target "$bc_mode" \
            --device "$DEVICE" \
            $gbrl_args
    done
}

# Main dispatch

if [[ "$STEP" == "generate" || "$STEP" == "all" ]]; then
    for game in $(get_games); do
        generate_dataset "$game"
    done
fi

if [[ "$STEP" == "train" || "$STEP" == "all" ]]; then
    for game in $(get_games); do
        echo "==> Split-RL: $game seed=$SEED"
        train_baseline_algo awr_gbrl_splitrl "$game" "$SEED"
    done
fi

if [[ "$STEP" == "baselines" || "$STEP" == "all" ]]; then
    for game in $(get_games); do
        train_baselines "$game" "$SEED"
    done
fi

if [[ "$STEP" == "ablation" || "$STEP" == "all" ]]; then
    for game in $(get_games); do
        train_ablation "$game" "$SEED"
    done
fi

echo ""
echo "Done."
