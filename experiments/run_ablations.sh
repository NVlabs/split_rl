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
# Split-RL: Constrained RL ablations
#
# Usage:
#   cd constrained_rl/
#   bash ../experiments/run_ablations.sh [ablation] [seeds...]
#
# Ablations:
#   label_in_obs    Baselines receive the one-hot guidance label as an observation feature
#   label_mask      Baselines apply each objective only to samples carrying its label
#   lambda_penalty  Split-RL label-purity strength lambda_0 (CityLearn Solar Ramp Reserve)
#   label_noise     Split-RL with labels redrawn uniformly with probability p (MiniGrid)
#   conflict_freq   Priority-event frequency, all algorithms (SUMO Grid 4x4)
#   all             Everything above
#
# Without seeds, the paper seeds are read from config/{domain}.yaml.
# ============================================================================
set -euo pipefail

ABLATION=${1:-all}
shift $(( $# < 1 ? $# : 1 ))
CLI_SEEDS=("$@")

RUNNER="$(dirname "${BASH_SOURCE[0]}")/run_constrained_rl.sh"
BASELINES=(ppo_lag ppo_lag_gbrl cpo cup ipo)
ALL_ALGOS=(split_rl "${BASELINES[@]}")
LAMBDA_PENALTIES=(0.0 0.5 1.0 2.0 5.0 10.0)
NOISE_PROBS=(0.0 0.1 0.25 0.5 1.0)
CLEAN_EPISODE_PROBS=(0.0 0.25 0.5 0.75 0.9)  # p_conflict = 1 - clean_episode_prob

# seeds <domain> <yaml key>: CLI seeds if given, otherwise the list stored in the config
seeds() {
    if [[ ${#CLI_SEEDS[@]} -gt 0 ]]; then
        echo "${CLI_SEEDS[@]}"
    else
        python -c "import yaml; print(' '.join(map(str, yaml.safe_load(open('config/$1.yaml'))['$2'])))"
    fi
}

# load_seeds <domain> <yaml key>: sets SEED_LIST, exiting if no seeds are found
load_seeds() {
    SEED_LIST=$(seeds "$1" "$2")
    [[ -n "$SEED_LIST" ]] || { echo "No seeds for $1/$2" >&2; exit 1; }
}

# Run every baseline with the given label flag on all 15 scenarios
run_label_ablation() {
    local flag=$1
    for algo in "${BASELINES[@]}"; do
        load_seeds minigrid seeds
        for seed in $SEED_LIST; do
            bash "$RUNNER" minigrid "$algo" "$seed" all "$flag" true
        done
        load_seeds sumo seeds
        for seed in $SEED_LIST; do
            bash "$RUNNER" sumo "$algo" "$seed" all "$flag" true
        done
        load_seeds citylearn ablation_seeds
        for seed in $SEED_LIST; do
            bash "$RUNNER" citylearn "$algo" "$seed" all "$flag" true
        done
    done
}

run_lambda_penalty() {
    load_seeds citylearn ablation_seeds
    for seed in $SEED_LIST; do
        for lp in "${LAMBDA_PENALTIES[@]}"; do
            bash "$RUNNER" citylearn split_rl "$seed" solar_ramp_reserve --lambda_penalty "$lp"
        done
    done
}

run_label_noise() {
    load_seeds minigrid label_noise_seeds
    for seed in $SEED_LIST; do
        for p in "${NOISE_PROBS[@]}"; do
            bash "$RUNNER" minigrid split_rl "$seed" all --label_noise_prob "$p"
        done
    done
}

run_conflict_freq() {
    load_seeds sumo seeds
    for seed in $SEED_LIST; do
        for cep in "${CLEAN_EPISODE_PROBS[@]}"; do
            for algo in "${ALL_ALGOS[@]}"; do
                CLEAN_EPISODE_PROB="$cep" bash "$RUNNER" sumo "$algo" "$seed" grid4x4
            done
        done
    done
}

case "$ABLATION" in
    label_in_obs)   run_label_ablation --label_in_obs ;;
    label_mask)     run_label_ablation --label_mask ;;
    lambda_penalty) run_lambda_penalty ;;
    label_noise)    run_label_noise ;;
    conflict_freq)  run_conflict_freq ;;
    all)
        run_label_ablation --label_in_obs
        run_label_ablation --label_mask
        run_lambda_penalty
        run_label_noise
        run_conflict_freq
        ;;
    *)
        echo "Unknown ablation: $ABLATION"
        echo "Choose from: label_in_obs, label_mask, lambda_penalty, label_noise, conflict_freq, all"
        exit 1
        ;;
esac
