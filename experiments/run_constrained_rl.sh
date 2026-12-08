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
# Split-RL: Constrained RL Experiments (MiniGrid, SUMO-RL, CityLearn)
#
# Hyperparameters are loaded from config/{domain}.yaml files.
#
# Usage:
#   cd constrained_rl/
#   bash ../experiments/run_constrained_rl.sh [domain] [algo] [seed] [scenario] [extra train.py args...]
#
# The optional [scenario] argument selects a specific environment/scenario
# instead of running all. Use "all" (default) to run everything.
#
#   MiniGrid scenarios:  dynamic_crossing, fragile_crossing, corner
#   SUMO scenarios:      arterial4x4, grid4x4, single-vhvh
#                        (each runs all 3 cost functions; append _bus, _convoy,
#                         or _premium to run a single cost fn, e.g. arterial4x4_bus)
#   CityLearn scenarios: arbitrage_vs_buffer, demand_response, solar_ramp_reserve
#
# Examples:
#   bash ../experiments/run_constrained_rl.sh minigrid split_rl 0
#   bash ../experiments/run_constrained_rl.sh minigrid split_rl 0 dynamic_crossing
#   bash ../experiments/run_constrained_rl.sh sumo split_rl 0 arterial4x4
#   bash ../experiments/run_constrained_rl.sh sumo split_rl 0 arterial4x4_bus
#   bash ../experiments/run_constrained_rl.sh citylearn split_rl 0 demand_response
#   bash ../experiments/run_constrained_rl.sh all split_rl 0
#   bash ../experiments/run_constrained_rl.sh all split_rl all     # all paper seeds
#
# Label ablations:
#   bash ../experiments/run_constrained_rl.sh sumo split_rl 0 arterial4x4 --label_noise_prob 0.5
#   bash ../experiments/run_constrained_rl.sh sumo ppo_lag 0 all --label_mask true
#   bash ../experiments/run_constrained_rl.sh sumo cpo 0 all --label_in_obs true
#
# Environment variables: DEVICE (cuda), LOG_DIR (./logs), CLEAN_EPISODE_PROB (0.5, SUMO only)
# ============================================================================
set -euo pipefail

DOMAIN=${1:-all}
ALGO=${2:-split_rl}
SEED=${3:-0}
SCENARIO=${4:-all}
shift $(( $# < 4 ? $# : 4 ))
EXTRA_ARGS=("$@")
DEVICE=${DEVICE:-cuda}
LOG_DIR=${LOG_DIR:-./logs}
# SUMO only: probability that an episode has no priority event (p_conflict = 1 - this)
CLEAN_EPISODE_PROB=${CLEAN_EPISODE_PROB:-0.5}
CONFIG_DIR="config"

# Environments
MINIGRID_ENVS=("MiniGrid-DynamicCrossing-v0" "MiniGrid-FragileCrossing-v0" "MiniGrid-Corner-v0")
SUMO_ENVS=("sumo-arterial4x4-v0" "sumo-grid4x4-v0" "sumo-single-vhvh-v0")
SUMO_COST_FNS=("bus_priority" "convoy_priority" "premium_priority")
CITYLEARN_SCENARIOS=("arbitrage_vs_buffer" "demand_response" "solar_ramp_reserve")

# Convert the shared + algo sections of a YAML config to --key value CLI args
# (algo values override shared ones). Tokens are NUL-delimited so values
# containing spaces or braces survive word splitting.
yaml_to_args() {
    local yaml_file=$1 section=$2
    python -c "
import json, yaml, sys
with open('${yaml_file}') as f:
    cfg = yaml.safe_load(f)
shared = cfg.get('shared', {})
algo = cfg.get('${section}', {})
merged = {**shared, **algo}
skip = {'algo_type'}
for k, v in merged.items():
    if k in skip:
        continue
    if isinstance(v, bool):
        v = str(v)
    elif isinstance(v, (dict, list)):
        v = json.dumps(v)
    sys.stdout.write(f'--{k}\0{v}\0')
"
}

run_experiment() {
    local domain=$1 algo=$2 env_name=$3 seed=$4
    shift 4
    local extra_args=("$@")

    local yaml_file="${CONFIG_DIR}/${domain}.yaml"
    if [[ ! -f "$yaml_file" ]]; then
        echo "ERROR: Config file not found: $yaml_file"
        exit 1
    fi

    echo "==> ${domain} ${algo}: ${env_name} seed=${seed}"

    local algo_args=()
    while IFS= read -r -d '' token; do
        algo_args+=("$token")
    done < <(yaml_to_args "$yaml_file" "$algo")

    python scripts/train.py \
        "${algo_args[@]}" \
        --env_type "$domain" --algo_type "$algo" --env_name "$env_name" \
        --seed "$seed" --device "$DEVICE" \
        --total_n_steps 1000000 \
        --log_dir "$LOG_DIR" --wandb false --verbose 1 \
        "${extra_args[@]}"
}

# MiniGrid
# Scenario filter: dynamiccrossing, fragilecrossing, corner, or all
# (underscores/hyphens are stripped for matching, so dynamic_crossing also works)
run_minigrid() {
    local algo=$1 seed=$2
    for env in "${MINIGRID_ENVS[@]}"; do
        if [[ "$SCENARIO" != "all" ]]; then
            local env_norm="${env,,}" ; env_norm="${env_norm//[-_]/}"
            local scn_norm="${SCENARIO,,}" ; scn_norm="${scn_norm//[-_]/}"
            [[ "$env_norm" != *"${scn_norm}"* ]] && continue
        fi
        run_experiment minigrid "$algo" "$env" "$seed" "${EXTRA_ARGS[@]}"
    done
}

# SUMO
# Scenario filter: arterial4x4, grid4x4, single-vhvh (runs all cost fns),
#   or append _bus/_convoy/_premium to select a single cost fn.
run_sumo() {
    local algo=$1 seed=$2
    for env in "${SUMO_ENVS[@]}"; do
        if [[ "$SCENARIO" != "all" ]]; then
            # Strip the optional _bus/_convoy/_premium suffix to get the network
            local net_filter="${SCENARIO%%_bus}" ; net_filter="${net_filter%%_convoy}" ; net_filter="${net_filter%%_premium}"
            [[ "$env" != *"${net_filter}"* ]] && continue
        fi
        for cost_fn in "${SUMO_COST_FNS[@]}"; do
            if [[ "$SCENARIO" != "all" ]]; then
                if [[ "$SCENARIO" == *_bus ]]; then
                    [[ "$cost_fn" != "bus_priority" ]] && continue
                elif [[ "$SCENARIO" == *_convoy ]]; then
                    [[ "$cost_fn" != "convoy_priority" ]] && continue
                elif [[ "$SCENARIO" == *_premium ]]; then
                    [[ "$cost_fn" != "premium_priority" ]] && continue
                fi
            fi
            run_experiment sumo "$algo" "$env" "$seed" \
                --env_kwargs "{\"cost_fn\": \"${cost_fn}\", \"clean_episode_prob\": ${CLEAN_EPISODE_PROB}}" "${EXTRA_ARGS[@]}"
        done
    done
}

# CityLearn
# Scenario filter: arbitrage_vs_buffer, demand_response, solar_ramp_reserve, or all
run_citylearn() {
    local algo=$1 seed=$2
    local env_name="citylearn_challenge_2023_phase_2_local_evaluation"
    for scenario in "${CITYLEARN_SCENARIOS[@]}"; do
        if [[ "$SCENARIO" != "all" && "$scenario" != "$SCENARIO" ]]; then
            continue
        fi
        run_experiment citylearn "$algo" "$env_name" "$seed" \
            --env_kwargs "{\"scenario\": \"${scenario}\"}" "${EXTRA_ARGS[@]}"
    done
}

# Seeds: an integer, or "all" for the paper seeds listed under `seeds:` in config/{domain}.yaml
domain_seeds() {
    local domain=$1
    if [[ "$SEED" == "all" ]]; then
        python -c "import yaml; print(' '.join(map(str, yaml.safe_load(open('${CONFIG_DIR}/${domain}.yaml'))['seeds'])))"
    else
        echo "$SEED"
    fi
}

# Main dispatch
case "$DOMAIN" in
    minigrid|sumo|citylearn|all) ;;
    *) echo "Unknown domain: $DOMAIN (choose minigrid, sumo, citylearn, all)"; exit 1 ;;
esac

for domain in minigrid sumo citylearn; do
    if [[ "$DOMAIN" == "$domain" || "$DOMAIN" == "all" ]]; then
        seeds=$(domain_seeds "$domain")
        for seed in $seeds; do
            "run_${domain}" "$ALGO" "$seed"
        done
    fi
done

echo ""
echo "Done. Logs saved to $LOG_DIR"
