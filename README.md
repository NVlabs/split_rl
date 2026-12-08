# Split-RL: Local Conflict Resolution in Reinforcement Learning

Official code for **Split-RL: Local Conflict Resolution in Reinforcement Learning** (NeurIPS 2026), by Benjamin Fuhrer, Chen Tessler, and Gal Dalal.

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![GBRL](https://img.shields.io/badge/built%20on-GBRL%201.2.0-76b900.svg)](https://github.com/NVlabs/gbrl)

## Overview

RL policies are often trained on feedback that conflicts only locally. A robot may favor speed in open space but precision in a tight gap. Neural networks share every parameter across all samples, so they average these conflicting updates. Standard gradient-boosted trees (GBT) do the same: they fit an aggregated gradient before samples reach the leaves.

**Split-RL** is a GBT-based RL algorithm that uses *guidance labels* to isolate these signals during tree construction. A label marks which objective should dominate a sample. Labels can come from heuristics, sensor-derived events, or existing rule-based systems. They are used only during training; the deployed policy maps state to action with no label.

![Split-RL overview](docs/images/split_rl_overview.png)

When building each tree, Split-RL:

1. **Scores objectives separately.** Each objective's gradient is scored independently for every candidate split.
2. **Weights scores by density.** Scores are combined using the label prevalence in each node.
3. **Penalizes impure splits under conflict.** When the objective gradients conflict, splits that fail to separate the labels are penalized. The penalty strength is `lambda_penalty` (λ₀); λ₀ = 0 reduces to a standard GBT score.
4. **Aggregates locally.** Once the tree topology is fixed, each leaf update is a density-weighted average of the per-objective gradients.

We evaluate Split-RL on **constrained RL** (reward vs. cost) and on **offline RL from mixed-quality data** (imitation vs. policy improvement).

## Repository structure

Split-RL's tree learner, including the label-guided split scoring, is part of [GBRL](https://github.com/NVlabs/gbrl) (`gbrl==1.2.0`); see its [Split-RL guide](https://github.com/NVlabs/gbrl/blob/master/docs/split_rl.rst) for the library-level API. This repository contains the experiments:

| Directory | Contents |
|-----------|----------|
| [`constrained_rl/`](constrained_rl/README.md) | Constrained RL (reward vs. cost) on MiniGrid, SUMO-RL and CityLearn: Split-RL, PPO-Lagrangian, CPO, CUP, IPO |
| [`offline_rl/`](offline_rl/README.md) | Offline RL from mixed-quality Atari RAM datasets: Split-RL, AWR-GBRL, AWR-NN, CQL, BCQ, Decision Transformer |
| `experiments/` | Shell scripts that reproduce the paper |

## Installation

**Prerequisites:** Python 3.10 and an NVIDIA GPU with CUDA.

```bash
pip install -r requirements.txt
python -c "import gbrl; print(gbrl.__version__, gbrl.cuda_available())"
```

`pyproject.toml` declares the same dependencies for Poetry users.

## Quick start

```bash
# Constrained RL: Split-RL on every MiniGrid environment
cd constrained_rl
bash ../experiments/run_constrained_rl.sh minigrid split_rl 0

# Offline RL: generate datasets and train Split-RL on one game
cd ../offline_rl
bash ../experiments/run_offline_rl.sh generate MsPacmanNoFrameskip-v4
bash ../experiments/run_offline_rl.sh train MsPacmanNoFrameskip-v4 0
```

See [constrained_rl/README.md](constrained_rl/README.md) and [offline_rl/README.md](offline_rl/README.md) for all domains, baselines, ablations and paper-reproduction commands.

## Results

Selected figures from the paper. Shading shows ±1 std across seeds and dashed lines mark the cost limit.

**Priority-event frequency (SUMO-RL, Grid 4×4).** Split-RL keeps cost low even when conflicts are rare, while keeping throughput competitive.

![SUMO conflict frequency](docs/images/sumo_conflict_frequency.png)

**Label-purity regularization (CityLearn Solar Ramp Reserve).** With λ₀ = 0 or a small λ₀, Split-RL stays above the cost limit. A large enough λ₀ makes it feasible without losing reward.

![Lambda penalty ablation](docs/images/lambda_penalty_citylearn.png)

**Robustness to label noise (MiniGrid).** Cost stays near its noise-free value up to p = 0.25 and rises once p ≥ 0.5. Reward is essentially unchanged across the whole sweep.

![Label noise ablation](docs/images/minigrid_noise_reward_cost.png)

**Routing density (FragileCrossing).** States where the cost label fires during rollouts reach leaves dominated by cost-labelled training data. The label is never an input at evaluation, so the trees recover the conflict structure from the observation alone.

![Routing density](docs/images/routing_density_fragilecrossing.png)

## Reproducibility

GPU tree training is not bit-for-bit deterministic, because floating-point summation order varies between runs. Re-running with the provided hyperparameters and seeds should reproduce the reported results within the reported variance.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{fuhrer2026splitrl,
title={Split-{RL}: Local Conflict Resolution in Reinforcement Learning},
author={Benjamin Fuhrer, Chen Tessler, Gal Dalal},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=RUIN0YgMdQ}
}
```

## License

Copyright © 2024-2026, NVIDIA Corporation. All rights reserved.

This work is made available under the [MIT License](LICENSE).

The following third-party code is included in this repository, in modified form. Files containing it say so in their headers.

| Project | License | Used in |
|---------|---------|---------|
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | [MIT](LICENSES/SB3-MIT-LICENSE) | `constrained_rl/` (via [GBRL_SB3](https://github.com/NVlabs/gbrl_sb3)), `offline_rl/ale_subprocess/atari_wrappers.py` |
| [SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) | [MIT](LICENSES/SB3-CONTRIB-MIT-LICENSE) | `constrained_rl/algos/cpo.py` |
| [OmniSafe](https://github.com/PKU-Alignment/omnisafe) | [Apache 2.0](LICENSES/OMNISAFE-APACHE2-LICENSE) | `constrained_rl/algos/{cpo,cup,ipo}.py` |
| [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) | [MIT](LICENSES/RLZOO-MIT-LICENSE) | `constrained_rl/config/args.py`, `constrained_rl/utils/helpers.py` |
| [MiniGrid](https://github.com/Farama-Foundation/Minigrid) | [Apache 2.0](LICENSES/MINIGRID-APACHE2-LICENSE) | `constrained_rl/env/` (MiniGrid environments) |
| [d3rlpy](https://github.com/takuseno/d3rlpy) | [MIT](LICENSES/D3RLPY-MIT-LICENSE) | `offline_rl/d3rlpy/` (modified copy of v2.8.1) |

Packages installed from `requirements.txt` are not distributed with this repository and are governed by their own licenses.

**Model weights.** The MIT license covers the code in this repository only. It does not cover, establish or change the terms of any third-party model weights. The offline RL experiments use pre-trained Atari checkpoints that this repository does not include or redistribute; users obtain them from their upstream sources and are responsible for complying with the applicable upstream terms. See [offline_rl/README.md](offline_rl/README.md#expert-checkpoints).

## Contributing

To contribute to Split-RL, please review and sign the Contributor License Agreement (CLA) available at: [CLA.md](CLA.md)
