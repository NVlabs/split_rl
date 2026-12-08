# Split-RL: Offline RL

This directory is a modified copy of [d3rlpy](https://github.com/takuseno/d3rlpy) v2.8.1 that adds AWR-GBRL, AWR-NN and Split-RL (label-guided AWR-GBRL). Only the parts of d3rlpy used by the paper's methods and baselines (discrete CQL, discrete BCQ, discrete Decision Transformer) are kept. Files that come from d3rlpy keep a d3rlpy notice in their header.

See the [main README](../README.md) for installation, and run everything below from this directory.

## Usage

```bash
cd offline_rl
bash ../experiments/run_offline_rl.sh [step] [game] [seed]
```

| Argument | Options |
|----------|---------|
| `step` | `generate`, `train`, `baselines`, `ablation`, `all` |
| `game` | An Atari environment ID from the table below, or `all` (default) |
| `seed` | Any integer (default `0`) |

```bash
# 1. Generate expert + non-expert RAM datasets
#    (Qbert needs a local expert checkpoint, see "Expert checkpoints")
EXPERT_DIR=/path/to/experts bash ../experiments/run_offline_rl.sh generate QbertNoFrameskip-v4

# 2. Train Split-RL on every dataset size (10K-200K total transitions, plus the full dataset)
bash ../experiments/run_offline_rl.sh train QbertNoFrameskip-v4 0

# 3. Train the baselines (CQL, BCQ, DT, AWR-NN, AWR-GBRL) on every dataset size
bash ../experiments/run_offline_rl.sh baselines QbertNoFrameskip-v4 0

# 4. BC-target ablation (full dataset): AWR+BC (NN and GBRL) with all / expert / masked BC targets
bash ../experiments/run_offline_rl.sh ablation QbertNoFrameskip-v4 0

# Everything, all games
bash ../experiments/run_offline_rl.sh all
```

`DATASET_SIZES` in the runner script counts transitions per source. Because datasets are a 1:1 mixture, the total dataset is twice that size.

The paper trains each method once per game and dataset size (training seed 0) and evaluates it on 5 environment seeds × 10 episodes (the `--n_eval_seeds` and `--eval_episodes` defaults of `eval_baselines_atari_ram.py`). Hyperparameters are in `config/atari.yaml`.

## Games

The experiments use 11 Atari games with 128-byte RAM observations. Each dataset is a 1:1 mixture of expert and non-expert transitions. Experts are pre-trained pixel-based policies; the source is detected from the environment name.

| Game | Environment ID | Expert source |
|------|----------------|---------------|
| Qbert | `QbertNoFrameskip-v4` | SB3 PPO (local checkpoint) |
| Seaquest | `SeaquestNoFrameskip-v4` | SB3 PPO (local checkpoint) |
| Pong | `PongNoFrameskip-v4` | SB3 PPO (local checkpoint) |
| Space Invaders | `SpaceInvadersNoFrameskip-v4` | SB3 PPO (local checkpoint) |
| Ms. Pac-Man | `MsPacmanNoFrameskip-v4` | SB3 PPO |
| Alien | `AlienNoFrameskip-v4` | CleanRL IMPALA-Net (JAX, converted to PyTorch) |
| Frostbite | `FrostbiteNoFrameskip-v4` | CleanRL IMPALA-Net |
| Gravitar | `GravitarNoFrameskip-v4` | CleanRL IMPALA-Net |
| Kung-Fu Master | `KungFuMasterNoFrameskip-v4` | CleanRL IMPALA-Net |
| Amidar | `AmidarNoFrameskip-v4` | CleanRL IMPALA-Net |
| Bank Heist | `BankHeistNoFrameskip-v4` | CleanRL IMPALA-Net |

## Algorithms

| Algorithm | Model | Entry point |
|-----------|-------|-------------|
| Split-RL | GBT | `examples/eval_baselines_atari_ram.py --algo awr_gbrl_splitrl` |
| AWR-GBRL | GBT | `examples/eval_baselines_atari_ram.py --algo awr_gbrl` |
| AWR+BC (GBRL), ablation only | GBT | `examples/eval_baselines_atari_ram.py --algo awr_gbrl_bc --bc_target {all,expert,masked}` |
| AWR-NN | NN | `examples/eval_baselines_atari_ram.py --algo awr_nn` |
| AWR+BC (NN), ablation only | NN | `examples/eval_baselines_atari_ram.py --algo awr_bc_nn --bc_target {all,expert,masked}` |
| CQL | NN | `examples/eval_baselines_atari_ram.py --algo discrete_cql` |
| BCQ | NN | `examples/eval_baselines_atari_ram.py --algo discrete_bcq` |
| Decision Transformer | NN | `examples/eval_baselines_atari_ram.py --algo discrete_dt` |

In the BC-target ablation, `all` applies AWR and BC to every sample, `expert` applies AWR to every sample and BC only to expert samples, and `masked` applies BC to expert samples and AWR only to non-expert samples. All three train on the full mixed dataset.

## Atari process isolation

The Atari environments come from the [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment) (`ale-py`, GPL-2.0). ALE never runs in the process that uses CUDA. The dataset generator and the training/evaluation script create and step every Atari environment in a separate, CPU-only worker process (`ale_subprocess/worker.py`), which has CUDA devices hidden and refuses to start if torch, JAX or TensorFlow are imported. The CUDA process exchanges actions, observations, rewards and RAM with the worker over pipes and never imports `ale_py`. The worker applies the same wrappers, seeding and auto-reset behaviour as SB3's `make_atari_env` + `VecFrameStack`, so it produces the same trajectories.

## Expert checkpoints

The datasets are generated with pre-trained Atari policies. This repository does not include or redistribute any of them; they are obtained from their upstream sources when you run the code. The MIT license of this repository covers its code only. It does not cover, establish or change the terms of these third-party model weights, and you are responsible for complying with the applicable upstream terms. This repository also does not distribute datasets or models generated from these checkpoints.

**Downloaded automatically.** `scripts/generate_atari_ram_dataset.py` downloads these checkpoints from the Hugging Face Hub when you run it:

| Checkpoints | Author | Trained with | Upstream terms |
|-------------|--------|--------------|----------------|
| [`sb3/ppo-MsPacmanNoFrameskip-v4`](https://huggingface.co/sb3/ppo-MsPacmanNoFrameskip-v4) | SB3 team (Antonin Raffin) | [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) | The file is byte-identical to `ppo/MsPacmanNoFrameskip-v4_1` in [DLR-RM/rl-trained-agents](https://github.com/DLR-RM/rl-trained-agents), which is MIT-licensed |
| `cleanrl/{Alien,Frostbite,Gravitar,KungFuMaster,Amidar,BankHeist}-v5-ppo_atari_envpool_async_jax_scan_impalanet_machado-seed1` ([example](https://huggingface.co/cleanrl/Alien-v5-ppo_atari_envpool_async_jax_scan_impalanet_machado-seed1)) | CleanRL developers | [CleanRL](https://github.com/vwxyzjn/cleanrl) | The model cards do not declare a license. The CleanRL code is MIT-licensed |

**Not provided (Qbert, Seaquest, Pong, Space Invaders).** For these games the code neither downloads nor uses a specific checkpoint. The paper used the SB3 PPO agents published by Thomas Simonini on the Hugging Face Hub, `ThomasSimonini/ppo-<game>NoFrameskip-v4` (file `ppo-<game>NoFrameskip-v4.zip`, for `<game>` in Qbert, Seaquest, Pong, SpaceInvaders). They were trained with Stable-Baselines3 PPO (`CnnPolicy`, `make_atari_env` + 4-frame stacking). Their model cards do not declare a license. Any SB3 PPO `CnnPolicy` checkpoint trained on the same `*NoFrameskip-v4` environment can be used, but results will differ from the paper if it is not the one listed above.

To generate these datasets, place the checkpoints in a folder as `ppo-<env id>.zip` and pass it to the runner, or pass a single file to the generator:

```bash
EXPERT_DIR=/path/to/experts bash ../experiments/run_offline_rl.sh generate QbertNoFrameskip-v4
python scripts/generate_atari_ram_dataset.py --env QbertNoFrameskip-v4 --expert_path /path/to/experts/ppo-QbertNoFrameskip-v4.zip
```
