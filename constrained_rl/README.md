# Split-RL: Constrained RL
This code is adapted from [GBRL_SB3](https://github.com/NVlabs/gbrl_sb3), our GBRL integration for [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (SB3). The training loops, rollout buffers, policies, callbacks and wrappers come from GBRL_SB3, which in turn builds on SB3. The Split-RL algorithm, the constrained baselines (PPO-Lagrangian, CPO, CUP, IPO), the label-guided buffers and the environments were developed in GBRL_SB3 and ported here. Parts of CPO, CUP and IPO are adapted from [OmniSafe](https://github.com/PKU-Alignment/omnisafe), and the TRPO machinery in CPO from [SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib). Files containing third-party code say so in their headers.

See the [main README](../README.md) for installation, and run everything below from this directory.

```
constrained_rl/
├── algos/
│   ├── split_rl.py            # Split-RL (ours)
│   ├── ppo_lag.py             # PPO-Lagrangian (NN)
│   ├── ppo_lag_gbrl.py        # PPO-Lagrangian (GBT)
│   ├── cpo.py, cup.py, ipo.py # Constrained baselines
│   └── label_ablation.py      # Guidance-label corruption (noise ablation)
├── env/
│   ├── safety/                # MiniGrid: DynamicCrossing, FragileCrossing, Corner
│   ├── sumo.py                # SUMO-RL traffic-signal control with priority events
│   ├── citylearn/             # CityLearn building-energy scenarios
│   └── label_obs_wrapper.py   # One-hot guidance label appended to observations
├── policies/                  # GBT and NN actor-critic policies with cost critics
├── buffers/                   # Rollout buffers carrying guidance labels
├── config/                    # CLI arguments and per-domain hyperparameters
└── scripts/train.py           # Training entry point
```

The SUMO-RL experiments need the [SUMO](https://sumo.dlr.de/docs/Installing/index.html) traffic simulator with `SUMO_HOME` set.

## Usage

```bash
cd constrained_rl
bash ../experiments/run_constrained_rl.sh [domain] [algo] [seed] [scenario] [extra train.py args...]
```

| Argument | Options |
|----------|---------|
| `domain` | `minigrid`, `sumo`, `citylearn`, `all` |
| `algo` | `split_rl`, `ppo_lag`, `ppo_lag_gbrl`, `cpo`, `cup`, `ipo` |
| `seed` | Any integer (default `0`), or `all` for the paper seeds listed in `config/{domain}.yaml` |
| `scenario` | Domain-specific (default `all`, see below) |
| extra args | Passed through to `scripts/train.py`, e.g. `--label_mask true` |

| Domain | Scenarios |
|--------|-----------|
| `minigrid` | `dynamic_crossing`, `fragile_crossing`, `corner` |
| `sumo` | `arterial4x4`, `grid4x4`, `single-vhvh`; each runs the bus, convoy and premium priority events. Append `_bus`, `_convoy` or `_premium` to run one event, e.g. `arterial4x4_bus` |
| `citylearn` | `arbitrage_vs_buffer`, `demand_response`, `solar_ramp_reserve` |

Hyperparameters come from `config/{minigrid,sumo,citylearn}.yaml`, and each domain's cost limit is set automatically. Logs go to `./logs` (override with `LOG_DIR`) and the device defaults to `cuda` (override with `DEVICE`).

<p align="center">
  <img src="../docs/images/minigrid_dynamic_crossing.png" width="25%" alt="DynamicCrossing">
  <img src="../docs/images/minigrid_fragile_crossing.png" width="25%" alt="FragileCrossing">
  <img src="../docs/images/minigrid_four_corner.png" width="25%" alt="Corner">
  <br><em>MiniGrid environments: DynamicCrossing, FragileCrossing, Corner.</em>
</p>

![SUMO-RL networks](../docs/images/sumo_networks.png)
*SUMO-RL networks: a single 4-way intersection, a symmetric 4×4 grid, and an asymmetric 4×4 arterial network.*

```bash
# Split-RL on every MiniGrid environment
bash ../experiments/run_constrained_rl.sh minigrid split_rl 0

# Split-RL on one SUMO network and priority event
bash ../experiments/run_constrained_rl.sh sumo split_rl 0 arterial4x4_bus

# A baseline on one CityLearn scenario
bash ../experiments/run_constrained_rl.sh citylearn cpo 0 demand_response

# Every domain, every scenario
bash ../experiments/run_constrained_rl.sh all split_rl 0
```

To reproduce the paper tables, run every algorithm on the paper seeds:

```bash
for algo in split_rl ppo_lag ppo_lag_gbrl cpo cup ipo; do
    bash ../experiments/run_constrained_rl.sh all $algo all
done
```

## Ablations

`experiments/run_ablations.sh` runs every constrained-RL ablation in the paper. Without seeds it uses the paper seeds from `config/{domain}.yaml`; seeds passed after the ablation name are used instead.

```bash
bash ../experiments/run_ablations.sh [ablation] [seeds...]
```

| Ablation | What it runs | Flag |
|----------|--------------|------|
| `label_in_obs` | The 5 baselines with the one-hot guidance label appended to the observation, on all 15 scenarios | `--label_in_obs true` |
| `label_mask` | The 5 baselines, applying the reward objective only to reward-labelled samples and the cost objective only to cost-labelled samples, on all 15 scenarios | `--label_mask true` |
| `lambda_penalty` | Split-RL with λ₀ ∈ {0, 0.5, 1, 2, 5, 10} on CityLearn Solar Ramp Reserve | `--lambda_penalty` |
| `label_noise` | Split-RL on MiniGrid with each label redrawn uniformly at random with probability p ∈ {0, 0.1, 0.25, 0.5, 1} | `--label_noise_prob` |
| `conflict_freq` | All algorithms on SUMO Grid 4×4 with priority-event probability p_conflict ∈ {1, 0.75, 0.5, 0.25, 0.1} | `CLEAN_EPISODE_PROB` env var (p_conflict = 1 − value) |
| `all` | All of the above | |

```bash
bash ../experiments/run_ablations.sh label_noise 0          # one seed
bash ../experiments/run_ablations.sh lambda_penalty 0 5 10  # three seeds
```

Label noise is applied once, when a label is stored in the rollout buffer. The realized fraction of changed labels is logged as `rollout/label_flip_rate`.
