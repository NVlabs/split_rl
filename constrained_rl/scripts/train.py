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

import os
import sys
import warnings
from pathlib import Path

# Use libsumo (in-process) instead of TraCI (TCP socket); it is much faster
os.environ.setdefault("LIBSUMO_AS_TRACI", "1")

ROOT_PATH = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_PATH))

from stable_baselines3.common.callbacks import (
    CallbackList, CheckpointCallback, StopTrainingOnNoModelImprovement)
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import (DummyVecEnv, VecNormalize,
                                              VecVideoRecorder)

from callback.callbacks import SafetyEvalCallback
from env.register_minigrid import register_minigrid_tests
from env.wrappers import (CategoricalDummyVecEnv,
                          MiniGridCategoricalObservationWrapper)
from env.label_obs_wrapper import VecLabelObsWrapper
from env.sumo import make_sumo_vec_env
from env.citylearn import SCENARIO_VEC_FACTORIES as CITYLEARN_SCENARIOS
from utils.helpers import set_seed, make_cost_vec_env

warnings.filterwarnings("ignore")

from algos.cpo import CPO
from algos.cup import CUP
from algos.ipo import IPO
from algos.ppo_lag import PPOLag
from algos.ppo_lag_gbrl import PPOLagGBRL
from algos.split_rl import SPLIT_RL

from config.args import parse_args, process_logging, process_policy_kwargs

NAME_TO_ALGO = {'split_rl': SPLIT_RL,
                'ppo_lag': PPOLag, 'ppo_lag_gbrl': PPOLagGBRL,
                'cpo': CPO, 'cup': CUP, 'ipo': IPO}
# Tree-based algorithms take categorical MiniGrid observations
CATEGORICAL_ALGOS = ['split_rl', 'ppo_lag_gbrl']

if __name__ == '__main__':
    args = parse_args()
    callback_list = []

    tensorboard_log = process_logging(args, callback_list)
    env, eval_env = None, None
    if args.env_kwargs is None:
        args.env_kwargs = {}
    if args.env_type == 'minigrid':
        register_minigrid_tests()
        from minigrid.wrappers import FlatObsWrapper
        wrapper_class = MiniGridCategoricalObservationWrapper if args.algo_type in CATEGORICAL_ALGOS else FlatObsWrapper
        vec_env_cls = CategoricalDummyVecEnv if args.algo_type in CATEGORICAL_ALGOS else DummyVecEnv
        env = make_cost_vec_env(args.env_name, n_envs=args.num_envs, seed=args.seed, env_kwargs=args.env_kwargs,
                           wrapper_class=wrapper_class, vec_env_cls=vec_env_cls)
        if args.evaluate:
            eval_env_kwargs = args.env_kwargs.copy()
            eval_env = make_cost_vec_env(args.env_name, n_envs=1, env_kwargs=eval_env_kwargs,
                                         wrapper_class=wrapper_class, vec_env_cls=vec_env_cls)
    elif args.env_type == 'sumo':
        sumo_kwargs = args.env_kwargs or {}
        env = make_sumo_vec_env(env_name=args.env_name, n_envs=args.num_envs,
                                seed=args.seed, **sumo_kwargs)
        if args.evaluate:
            eval_env = make_sumo_vec_env(env_name=args.env_name, n_envs=1,
                                         seed=args.seed, **sumo_kwargs)
    elif args.env_type == 'citylearn':
        citylearn_kwargs = dict(args.env_kwargs or {})
        scenario = citylearn_kwargs.pop('scenario', 'arbitrage_vs_buffer')
        make_cl_vec = CITYLEARN_SCENARIOS.get(scenario)
        if make_cl_vec is None:
            raise ValueError(f"Unknown CityLearn scenario '{scenario}'. "
                             f"Choose from: {list(CITYLEARN_SCENARIOS)}")
        env = make_cl_vec(env_name=args.env_name, n_envs=args.num_envs,
                          seed=args.seed, **citylearn_kwargs)
        if args.evaluate:
            eval_env = make_cl_vec(env_name=args.env_name, n_envs=1,
                                   seed=args.seed, **citylearn_kwargs)
    if args.label_in_obs:
        env = VecLabelObsWrapper(env, n_label_values=2)
        if eval_env is not None:
            eval_env = VecLabelObsWrapper(eval_env, n_label_values=2)

    if args.wrapper == 'normalize':
        args.wrapper_kwargs['gamma'] = args.gamma
        env = VecNormalize(env, **args.wrapper_kwargs)
    if args.save_every and args.save_every > 0 and args.specific_seed == args.seed:
        callback_list.append(CheckpointCallback(save_freq=int(args.save_every / args.num_envs),
                                                save_path=os.path.join(args.save_path,
                                                                       f'{args.env_type}/'
                                                                       f'{args.env_name}/{args.algo_type}'),
                                                name_prefix=f'{args.save_name}_seed_{args.seed}',
                                                verbose=1,
                                                save_vecnormalize=True))
    if eval_env is not None:
        stop_train_callback = None
        if args.eval_kwargs and args.eval_kwargs.get('stop_train', False):
            stop_train_callback = StopTrainingOnNoModelImprovement(
                max_no_improvement_evals=args.eval_kwargs.get('max_no_improvement_evals', 3),
                min_evals=args.eval_kwargs.get('min_evals', 5),
                verbose=1)
        if args.eval_kwargs.get('record', False):
            video_path = ROOT_PATH / f'videos/{args.env_type}/{args.env_name}/{args.algo_type}'
            if not os.path.exists(video_path):
                os.makedirs(video_path, exist_ok=True)

            eval_env = VecVideoRecorder(eval_env,
                                        video_folder=str(video_path),
                                        record_video_trigger=lambda x: x == 0,
                                        name_prefix=f'{args.save_name}_seed_{args.seed}_eval',
                                        video_length=args.eval_kwargs.get('video_length', 2000))

        # VecNormalize must be the outermost eval wrapper (outside VecVideoRecorder)
        # for sync_envs_normalization to find it
        if args.wrapper == 'normalize':
            eval_norm_kwargs = dict(args.wrapper_kwargs)
            eval_norm_kwargs['training'] = False
            eval_norm_kwargs['norm_reward'] = False
            eval_env = VecNormalize(eval_env, **eval_norm_kwargs)

        eval_callback = SafetyEvalCallback
        callback_list.append(eval_callback(
                                    eval_env,
                                    callback_on_new_best=None,
                                    callback_after_eval=stop_train_callback,
                                    best_model_save_path=None,
                                    log_path=None,
                                    deterministic=args.eval_kwargs.get('deterministic', True),
                                    eval_freq=int(args.eval_kwargs.get('eval_freq', 10000) / args.num_envs),
                                    n_eval_episodes=args.eval_kwargs.get('n_eval_episodes', 5),
                                    verbose=args.eval_kwargs.get('verbose', 1),
                                    ))
    callback = None
    if callback_list:
        callback = CallbackList(callback_list)
    set_seed(args.seed)

    algo_kwargs = process_policy_kwargs(args)
    print(f"Training with algo_kwargs: {algo_kwargs}")

    algo = NAME_TO_ALGO[args.algo_type](env=env, tensorboard_log=tensorboard_log, _init_setup_model=True, **algo_kwargs)

    algo.learn(total_timesteps=args.total_n_steps, callback=callback, log_interval=args.log_interval,
               progress_bar=False)

    if args.save_every > 0:
        print("End of training save")
        name_prefix = f'{args.env_type}/{args.env_name}/{args.algo_type}'
        model_path = os.path.join(args.save_path,
                                  f"{name_prefix}/{args.save_name}_seed_{args.seed}_{args.total_n_steps}_steps.zip")
        algo.save(model_path)
        if args.verbose >= 2:
            print(f"Saving model checkpoint to {model_path}")
        if algo.get_vec_normalize_env() is not None:
            vec_normalize_path = os.path.join(args.save_path,
                                              f"{name_prefix}_vecnormalize_{args.total_n_steps}_steps.pkl")
            algo.get_vec_normalize_env().save(vec_normalize_path)
            if args.verbose >= 2:
                print(f"Saving model VecNormalize to {vec_normalize_path}")

    # Final evaluation
    if args.evaluate and eval_env is not None:
        print("\n" + "=" * 60)
        print("Final evaluation after training")
        print("=" * 60)
        n_final_episodes = args.eval_kwargs.get('n_eval_episodes', 10)
        mean_reward, std_reward = evaluate_policy(
            algo, eval_env, n_eval_episodes=n_final_episodes,
            deterministic=args.eval_kwargs.get('deterministic', True))
        print(f"Final eval: mean_reward={mean_reward:.2f} +/- {std_reward:.2f} over {n_final_episodes} episodes")
        print("=" * 60)
