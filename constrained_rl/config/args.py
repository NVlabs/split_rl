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
#
# linear_schedule is adapted from RL Baselines3 Zoo
# (https://github.com/DLR-RM/rl-baselines3-zoo, rl_zoo3/utils.py),
# Copyright (c) 2019 Antonin RAFFIN, licensed under the MIT License
# (see LICENSES/RLZOO-MIT-LICENSE). Modifications Copyright (c) 2026, NVIDIA
# Corporation: docstring edited; behaviour unchanged.
##############################################################################

import argparse
import json
import os
from pathlib import Path
from typing import Callable, Optional, Union

import yaml
from torch.nn import ReLU, Tanh
from torch.optim import SGD, Adam
from wandb.integration.sb3 import WandbCallback

import wandb
from utils.helpers import convert_clip_range

str2Opt = {'adam': Adam, 'sgd': SGD}
str2Activation = {'relu': ReLU, 'tanh': Tanh}


ROOT_PATH = Path(__file__).parent

def get_value(x):
    if isinstance(x, dict):
        for key, value in x.items():
            x[key] = get_value(value)
    elif isinstance(x, str):
        if x.lower() in str2Activation:
            return str2Activation[x.lower()]
        if x.lower() in str2Opt:
            return str2Opt[x.lower()]
    return x


def linear_schedule(initial_value: Union[float, str]) -> Callable[[float], float]:
    """
    Linear learning rate schedule, adapted from RL Baselines3 Zoo.

    :param initial_value: (float or str)
    :return: (function)
    """
    # Force conversion to float
    initial_value_ = float(initial_value)

    def func(progress_remaining: float) -> float:
        """
        Progress will decrease from 1 (beginning) to 0
        :param progress_remaining: (float)
        :return: (float)
        """
        return progress_remaining * initial_value_

    return func


def preprocess_lr(lr: Union[str, float]) -> Union[float, Callable[[float], float]]:
    """Pre-process learning rate

    Args:
        lr (Union[str, float]): learning rate

    Returns:
        Union[float, Callable[[float], float]]: processed learning rate
    """
    if isinstance(lr, str):
        if ("_") in lr:
            _, initial_value = lr.split("_")
            initial_value = float(initial_value)
            return linear_schedule(initial_value)
        return float(lr)
    return lr


def json_string_to_list(json_string):
    """Convert a JSON string to a List."""
    if json_string is None or json_string.lower() in ('null', 'none'):
        return None
    try:
        loaded_list = json.loads(json_string)
        if not isinstance(loaded_list, list):
            raise argparse.ArgumentTypeError("The JSON string must represent a list.")
        return loaded_list
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"Invalid JSON format for list. Error: {e}")


def json_string_to_dict(json_string):
    """Convert a JSON string to a dictionary."""
    if json_string is None or json_string.lower() in ('null', 'none'):
        return None
    try:
        loaded_dict = json.loads(json_string)
        for key in loaded_dict:
            loaded_dict[key] = get_value(loaded_dict[key])
        return loaded_dict
    except json.JSONDecodeError:
        raise argparse.ArgumentTypeError('Invalid JSON format for dictionary.')


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('null', 'none'):
        return None
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        return v


def load_yaml_defaults(yaml_file: Optional[str] = None):
    if yaml_file is None:
        yaml_file = ROOT_PATH / 'defaults.yaml'
    with open(yaml_file, 'r') as file:
        return yaml.safe_load(file)


def parse_args():
    parser = argparse.ArgumentParser()
    # mandatory arguments
    parser.add_argument('--env_type', type=str, choices=['minigrid', 'sumo', 'citylearn'])
    parser.add_argument('--algo_type', type=str, choices=['split_rl', 'ppo_lag', 'ppo_lag_gbrl', 'cpo', 'cup', 'ipo'])
    parser.add_argument('--env_name', type=str)
    # env args
    parser.add_argument('--seed', type=int)
    parser.add_argument('--verbose', type=int)
    parser.add_argument('--total_n_steps', type=int)
    parser.add_argument('--num_envs', type=int)
    parser.add_argument('--log_interval', type=int)
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'])
    parser.add_argument('--evaluate', type=str2bool)
    parser.add_argument('--env_kwargs', type=json_string_to_dict)
    parser.add_argument('--eval_kwargs', type=json_string_to_dict)
    parser.add_argument('--wrapper', type=str)
    parser.add_argument('--wrapper_kwargs', type=json_string_to_dict)

    # logging args
    parser.add_argument('--wandb', type=str2bool)
    parser.add_argument('--run_name', type=str, help='name of run')
    parser.add_argument('--group_name', type=str, help='wandb group name')
    parser.add_argument('--project', type=str)
    parser.add_argument('--entity', type=str)
    parser.add_argument('--log_dir', type=str)
    # algo parameters
    parser.add_argument('--normalize_advantage', type=str2bool)
    parser.add_argument('--policy_kwargs', type=json_string_to_dict)
    parser.add_argument('--n_epochs', type=int)
    parser.add_argument('--n_steps', type=int)
    parser.add_argument('--ent_coef', type=float)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--gamma', type=float)
    parser.add_argument('--gae_lambda', type=float)
    parser.add_argument('--target_kl', type=float)
    parser.add_argument('--log_std_init', type=float)
    # NN parameters
    parser.add_argument('--learning_rate', type=str)
    parser.add_argument('--use_sde', type=str2bool)
    parser.add_argument('--max_grad_norm', type=float)
    parser.add_argument('--sde_sample_freq', type=int)
    parser.add_argument('--stats_window_size', type=int)
    # GBT optimizer params (policy / value / cost)
    parser.add_argument('--policy_algo', type=str)
    parser.add_argument('--policy_lr', type=str)
    parser.add_argument('--policy_beta_1', type=float)
    parser.add_argument('--policy_beta_2', type=float)
    parser.add_argument('--policy_eps', type=float)
    parser.add_argument('--policy_shrinkage', type=float)

    parser.add_argument('--value_algo', type=str)
    parser.add_argument('--value_lr', type=str)
    parser.add_argument('--value_beta_1', type=float)
    parser.add_argument('--value_beta_2', type=float)
    parser.add_argument('--value_eps', type=float)
    parser.add_argument('--value_shrinkage', type=float)

    parser.add_argument('--cost_algo', type=str)
    parser.add_argument('--cost_lr', type=str)
    parser.add_argument('--cost_beta_1', type=float)
    parser.add_argument('--cost_beta_2', type=float)
    parser.add_argument('--cost_eps', type=float)
    parser.add_argument('--cost_shrinkage', type=float)

    parser.add_argument('--log_std_lr', type=str)
    parser.add_argument('--min_log_std_lr', type=float)

    parser.add_argument('--max_value_grad_norm', type=float)
    parser.add_argument('--max_policy_grad_norm', type=float)
    parser.add_argument('--max_cost_grad_norm', type=float)
    parser.add_argument('--vf_coef', type=float)
    parser.add_argument('--clip_range')
    parser.add_argument('--clip_range_vf')
    parser.add_argument('--clip_range_cf')
    parser.add_argument('--fixed_std', type=str2bool)
    # GBT params
    parser.add_argument('--min_data_in_leaf', type=int)
    parser.add_argument('--max_depth', type=int)
    parser.add_argument('--n_bins', type=int)
    parser.add_argument('--par_th', type=int)
    parser.add_argument('--control_variates', type=str2bool)
    parser.add_argument('--shared_tree_struct', type=str2bool)
    parser.add_argument('--split_score_func', type=str, choices=['cosine', 'L2', 'l2', 'COSINE', 'Cosine'])
    parser.add_argument('--generator_type', type=str, choices=['Quantile', 'quantile', 'l2', 'Uniform', 'uniform'])
    parser.add_argument('--grow_policy', type=str, choices=['Oblivious', 'Greedy', 'greedy', 'oblivious'])
    parser.add_argument('--feature_weights', type=json_string_to_list)
    parser.add_argument('--lambda_penalty', type=float)
    # Saving params
    parser.add_argument('--save_name', type=str)
    parser.add_argument('--save_path', type=str)
    parser.add_argument('--save_every', type=int)
    parser.add_argument('--specific_seed', type=int)
    # Split-RL objectives and guidance-label ablations
    parser.add_argument('--lambda_objs', type=float, nargs='+')
    parser.add_argument('--label_noise_prob', type=float, default=0.0,
                        help='Split-RL: probability of redrawing a guidance label uniformly at random')
    parser.add_argument('--label_mask', type=str2bool, default=False,
                        help='PPO-Lag, PPO-Lag (GBT), IPO, CUP, CPO: apply the reward objective only to '
                             'reward-labelled samples and the cost objective only to cost-labelled samples')
    parser.add_argument('--label_in_obs', type=str2bool, default=False,
                        help='Append the one-hot guidance label to the observation')
    # PPO Lagrangian
    parser.add_argument('--cost_limit', type=float)
    parser.add_argument('--lagrangian_multiplier_init', type=float)
    parser.add_argument('--lambda_lr', type=float)
    parser.add_argument('--lambda_optimizer', type=str)
    parser.add_argument('--lagrangian_upper_bound', type=float)
    parser.add_argument('--cf_coef', type=float)
    # CPO
    parser.add_argument('--cg_damping', type=float)
    parser.add_argument('--cg_max_steps', type=int)
    parser.add_argument('--line_search_max_iter', type=int)
    parser.add_argument('--n_critic_updates', type=int)
    parser.add_argument('--line_search_shrinking_factor', type=float)
    parser.add_argument('--kappa', type=float)
    parser.add_argument('--penalty_max', type=float)
    # CUP
    parser.add_argument('--cup_target_kl', type=float)

    args = parser.parse_args()

    defaults = load_yaml_defaults()

    return get_defaults(args, defaults)


# Per-domain cost limits, used when cost_limit is not set explicitly, so that
# all constrained algorithms solve the same CMDP.

_SUMO_COST_LIMITS = {
    "bus_priority": 7.0,
    "convoy_priority": 6.0,
    "premium_priority": 15.0,
}

_CITYLEARN_COST_LIMIT = 5.0
_MINIGRID_COST_LIMIT = 0.1


def _auto_cost_limit(args) -> float:
    """Infer cost_limit from env_type and env_kwargs when not set explicitly."""
    env_type = getattr(args, "env_type", None) or ""
    env_kwargs = getattr(args, "env_kwargs", None) or {}

    if env_type == "sumo":
        cost_fn = env_kwargs.get("cost_fn", "")
        return _SUMO_COST_LIMITS.get(cost_fn, 10.0)

    if env_type == "citylearn":
        return _CITYLEARN_COST_LIMIT

    if env_type == "minigrid":
        return _MINIGRID_COST_LIMIT

    return 0.0


def get_defaults(args, defaults):
    # Set hardcoded defaults
    args.env_type = args.env_type if args.env_type else 'minigrid'
    args.algo_type = args.algo_type if args.algo_type else 'ppo_lag_gbrl'
    args.env_name = args.env_name if args.env_name else 'MiniGrid-Corner-v0'
    # Set defaults from YAML
    args.seed = args.seed if args.seed is not None else defaults['env']['seed']
    args.verbose = args.verbose if args.verbose is not None else defaults['env']['verbose']
    args.total_n_steps = args.total_n_steps if args.total_n_steps is not None else defaults['env']['total_n_steps']
    args.num_envs = args.num_envs if args.num_envs is not None else defaults['env']['num_envs']
    args.device = args.device if args.device is not None else defaults['env']['device']
    args.log_interval = args.log_interval if args.log_interval is not None else defaults['env']['log_interval']
    args.evaluate = args.evaluate if args.evaluate is not None else defaults['env']['evaluate']
    # Wrapper and env_kwargs
    args.wrapper = args.wrapper if args.wrapper is not None else defaults['env']['wrapper']
    args.env_kwargs = args.env_kwargs if args.env_kwargs is not None else defaults['env']['env_kwargs']
    args.eval_kwargs = args.eval_kwargs if args.eval_kwargs else defaults['env']['eval_kwargs']
    # Wrapper kwargs
    if args.wrapper == 'normalize' and args.wrapper_kwargs is None:
        args.wrapper_kwargs = defaults.get(args.algo_type, {}).get('wrapper_kwargs', {})
    # Logging defaults
    args.wandb = args.wandb if args.wandb is not None else False
    args.run_name = args.run_name if args.run_name is not None else defaults['logging']['run_name']
    args.group_name = args.group_name if args.group_name is not None else defaults['logging']['group_name']
    args.project = args.project if args.project is not None else defaults['logging']['project']
    args.entity = args.entity if args.entity is not None else defaults['logging']['entity']
    args.log_dir = args.log_dir if args.log_dir is not None else defaults['logging'].get('log_dir', 'runs')
    # Algorithm specific defaults
    algo_defaults = defaults.get(args.algo_type, {})
    args.normalize_advantage = args.normalize_advantage if args.normalize_advantage is not None else \
        algo_defaults.get('normalize_advantage', False)
    args.n_epochs = args.n_epochs if args.n_epochs is not None else algo_defaults.get('n_epochs', 10)
    args.n_steps = args.n_steps if args.n_steps is not None else algo_defaults.get('n_steps', 512)
    args.ent_coef = args.ent_coef if args.ent_coef is not None else algo_defaults.get('ent_coef', 0.01)
    args.batch_size = args.batch_size if args.batch_size is not None else algo_defaults.get('batch_size', 64)
    args.gamma = args.gamma if args.gamma is not None else algo_defaults.get('gamma', 0.99)
    args.gae_lambda = args.gae_lambda if args.gae_lambda is not None else algo_defaults.get('gae_lambda', 0.95)
    args.target_kl = args.target_kl if args.target_kl is not None else algo_defaults.get('target_kl', None)
    args.log_std_init = args.log_std_init if args.log_std_init is not None else algo_defaults.get('log_std_init', -2)
    args.vf_coef = args.vf_coef if args.vf_coef is not None else algo_defaults.get('vf_coef', 0.5)
    args.lambda_objs = args.lambda_objs if args.lambda_objs is not None else algo_defaults.get('lambda_objs', [1.0])
    args.clip_range = convert_clip_range(args.clip_range) if args.clip_range is not None else \
        algo_defaults.get('clip_range', 0.2)
    args.clip_range_vf = convert_clip_range(args.clip_range_vf) if args.clip_range_vf is not None else \
        algo_defaults.get('clip_range_vf', 0.2)
    args.max_policy_grad_norm = args.max_policy_grad_norm if args.max_policy_grad_norm is not None else \
        algo_defaults.get('max_policy_grad_norm', 150.0)
    args.max_value_grad_norm = args.max_value_grad_norm if args.max_value_grad_norm is not None else \
        algo_defaults.get('max_value_grad_norm', 100.0)
    args.max_cost_grad_norm = args.max_cost_grad_norm if args.max_cost_grad_norm is not None else \
        algo_defaults.get('max_cost_grad_norm', 100.0)
    args.fixed_std = args.fixed_std if args.fixed_std is not None else algo_defaults.get('fixed_std', False)
    args.min_log_std_lr = args.min_log_std_lr if args.min_log_std_lr is not None else \
        algo_defaults.get('min_log_std_lr', 1.e-6)
    args.log_std_lr = args.log_std_lr if args.log_std_lr is not None else algo_defaults.get('log_std_lr', 1.e-2)
    args.clip_range_cf = convert_clip_range(args.clip_range_cf) if args.clip_range_cf is not None else \
        algo_defaults.get('clip_range_cf', 0.2)
    args.cf_coef = args.cf_coef if args.cf_coef is not None else algo_defaults.get('cf_coef', 0.5)
    args.lambda_lr = args.lambda_lr if args.lambda_lr is not None else algo_defaults.get('lambda_lr', 0.035)
    args.lagrangian_multiplier_init = args.lagrangian_multiplier_init if args.lagrangian_multiplier_init is not None else algo_defaults.get('lagrangian_multiplier_init', 0.001)
    args.lambda_optimizer = args.lambda_optimizer if args.lambda_optimizer is not None else algo_defaults.get('lambda_optimizer', "Adam")
    args.lagrangian_upper_bound = args.lagrangian_upper_bound if args.lagrangian_upper_bound is not None else algo_defaults.get('lagrangian_upper_bound', None)
    args.cost_limit = args.cost_limit if args.cost_limit is not None else algo_defaults.get('cost_limit', None)
    if args.cost_limit is None:
        args.cost_limit = _auto_cost_limit(args)
    args.cg_damping = args.cg_damping if args.cg_damping is not None else algo_defaults.get('cg_damping', 0.1)
    args.cg_max_steps = args.cg_max_steps if args.cg_max_steps is not None else algo_defaults.get('cg_max_steps', 10)
    args.kappa = args.kappa if args.kappa is not None else algo_defaults.get('kappa', 0.01)
    args.penalty_max = args.penalty_max if args.penalty_max is not None else algo_defaults.get('penalty_max', 1.0)
    args.n_critic_updates = args.n_critic_updates if args.n_critic_updates is not None else algo_defaults.get('n_critic_updates', 10)
    args.line_search_max_iter = args.line_search_max_iter if args.line_search_max_iter is not None else \
        algo_defaults.get('line_search_max_iter', 15)
    args.line_search_shrinking_factor = args.line_search_shrinking_factor if args.line_search_shrinking_factor is not None else \
        algo_defaults.get('line_search_shrinking_factor', 0.8)
    args.cup_target_kl = args.cup_target_kl if args.cup_target_kl is not None else algo_defaults.get('cup_target_kl', 0.02)
    # NN Params
    args.learning_rate = preprocess_lr(args.learning_rate if args.learning_rate is not None else
                                       algo_defaults.get('learning_rate', 1.e-2))
    args.use_sde = args.use_sde if args.use_sde is not None else algo_defaults.get('use_sde', False)
    args.max_grad_norm = args.max_grad_norm if args.max_grad_norm is not None else \
        algo_defaults.get('max_grad_norm', 0.5)
    args.sde_sample_freq = args.sde_sample_freq if args.sde_sample_freq is not None \
        else algo_defaults.get('sde_sample_freq', -1)
    args.stats_window_size = args.stats_window_size if args.stats_window_size is not None \
        else algo_defaults.get('stats_window_size', 100)
    # Optimizer Params
    tree_optimizer_defaults = defaults['tree_optimizer']
    args.policy_algo = args.policy_algo if args.policy_algo is not None else \
        tree_optimizer_defaults['policy_optimizer']['algo']
    args.policy_lr = args.policy_lr if args.policy_lr is not None else \
        tree_optimizer_defaults['policy_optimizer']['lr']
    args.policy_beta_1 = args.policy_beta_1 if args.policy_beta_1 is not None else \
        tree_optimizer_defaults['policy_optimizer'].get('beta_1', 0.9)
    args.policy_beta_2 = args.policy_beta_2 if args.policy_beta_2 is not None else \
        tree_optimizer_defaults['policy_optimizer'].get('beta_2', 0.999)
    args.policy_eps = args.policy_eps if args.policy_eps is not None else \
        tree_optimizer_defaults['policy_optimizer'].get('eps', 1.0e-5)
    args.value_algo = args.value_algo if args.value_algo is not None else \
        tree_optimizer_defaults['value_optimizer']['algo']
    args.value_lr = args.value_lr if args.value_lr is not None else tree_optimizer_defaults['value_optimizer']['lr']
    args.value_beta_1 = args.value_beta_1 if args.value_beta_1 is not None else \
        tree_optimizer_defaults['value_optimizer'].get('beta_1', 0.9)
    args.value_beta_2 = args.value_beta_2 if args.value_beta_2 is not None else \
        tree_optimizer_defaults['value_optimizer'].get('beta_2', 0.999)
    args.value_eps = args.value_eps if args.value_eps is not None else \
        tree_optimizer_defaults['value_optimizer'].get('eps', 1.0e-5)
    args.cost_algo = args.cost_algo if args.cost_algo is not None else \
        tree_optimizer_defaults['cost_optimizer']['algo']
    args.cost_lr = args.cost_lr if args.cost_lr is not None else tree_optimizer_defaults['cost_optimizer']['lr']
    args.cost_beta_1 = args.cost_beta_1 if args.cost_beta_1 is not None else \
        tree_optimizer_defaults['cost_optimizer'].get('beta_1', 0.9)
    args.cost_beta_2 = args.cost_beta_2 if args.cost_beta_2 is not None else \
        tree_optimizer_defaults['cost_optimizer'].get('beta_2', 0.999)
    args.cost_eps = args.cost_eps if args.cost_eps is not None else \
        tree_optimizer_defaults['cost_optimizer'].get('eps', 1.0e-5)
    # Tree struct params
    tree_struct_defaults = defaults['tree_struct']
    args.max_depth = args.max_depth if args.max_depth is not None else tree_struct_defaults['max_depth']
    args.n_bins = args.n_bins if args.n_bins is not None else tree_struct_defaults['n_bins']
    args.min_data_in_leaf = args.min_data_in_leaf if args.min_data_in_leaf is not None \
        else tree_struct_defaults['min_data_in_leaf']
    args.par_th = args.par_th if args.par_th is not None else tree_struct_defaults['par_th']
    args.grow_policy = args.grow_policy if args.grow_policy is not None else \
        tree_struct_defaults['grow_policy']
    # GBRL Params
    gbrl_param_defaults = defaults['params']
    args.control_variates = args.control_variates if args.control_variates is not None else \
        gbrl_param_defaults['control_variates']
    args.split_score_func = args.split_score_func if args.split_score_func is not None else \
        gbrl_param_defaults['split_score_func']
    args.generator_type = args.generator_type if args.generator_type is not None else \
        gbrl_param_defaults['generator_type']
    args.shared_tree_struct = args.shared_tree_struct if args.shared_tree_struct is not None else \
        gbrl_param_defaults['shared_tree_struct']
    args.feature_weights = args.feature_weights if args.feature_weights is not None else \
        gbrl_param_defaults['feature_weights']
    args.lambda_penalty = args.lambda_penalty if args.lambda_penalty is not None else \
        gbrl_param_defaults.get('lambda_penalty', 1.0)
    # Saving params
    args.save_every = args.save_every if args.save_every is not None else defaults['save']['save_every']
    args.save_name = args.save_name if args.save_name is not None else defaults['save']['save_name']
    args.save_path = args.save_path if args.save_path is not None else defaults['save']['save_path']
    args.specific_seed = args.specific_seed if args.specific_seed is not None else defaults['save']['specific_seed']

    return args


def process_logging(args, callback_list):
    log_root = Path(os.getenv('LOG_DIR') or os.getenv('TRAIN_LOG_DIR') or args.log_dir or 'runs')
    log_root.mkdir(exist_ok=True, parents=True)

    if not args.wandb:
        tb_name = f'n_{args.env_type}_{args.run_name}_{args.env_name}_seed_{args.seed}'
        tensorboard_log = str(log_root / tb_name)
        return tensorboard_log

    wandb.init(project=args.project, group=None if args.group_name is None else
               args.group_name + '_' + args.algo_type + '_' + args.env_type + '_' + args.env_name,
               name=args.run_name + '_' + args.algo_type + '_' + args.env_type + '_' +
               args.env_name + '_seed_' + str(args.seed), mode="online",
               config=args.__dict__, entity=args.entity, monitor_gym=True, sync_tensorboard=True,
               save_code=False)

    callback_list.append(WandbCallback(
                         gradient_save_freq=0,
                         model_save_path=None,
                         verbose=1)
                         )
    tb_name = ''
    if args.group_name is not None:
        tb_name += f'g_{args.group_name}_'
    tb_name += f'n_{args.env_type}_{args.run_name}_{args.env_name}_seed_{args.seed}'
    tensorboard_log = str(log_root / tb_name)
    return tensorboard_log


def process_policy_kwargs(args):
    tree_params = {
                    "split_score_func": args.split_score_func,
                    'control_variates': args.control_variates,
                    "generator_type": args.generator_type,
                    "feature_weights": args.feature_weights,
                    "lambda_penalty": args.lambda_penalty,
                    "n_objs": 2,  # Split-RL: reward (label 0) and cost (label 1) objectives
                    'lambda_objs': args.lambda_objs,
                    }
    algo_kwargs = {}
    if args.algo_type == 'split_rl':
        algo_kwargs = {
            "clip_range": args.clip_range,
            "clip_range_vf": args.clip_range_vf,
            "normalize_advantage": args.normalize_advantage,
            "target_kl": args.target_kl,
            "n_epochs": args.n_epochs,
            "max_policy_grad_norm": args.max_policy_grad_norm,
            "max_value_grad_norm": args.max_value_grad_norm,
            "max_cost_grad_norm": args.max_cost_grad_norm,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "gae_lambda": args.gae_lambda,
            "gamma": args.gamma,
            "total_n_steps": args.total_n_steps,
            "policy_kwargs": args.policy_kwargs if args.policy_kwargs is not None else {
                "log_std_init": args.log_std_init,
                "shared_tree_struct": args.shared_tree_struct,
                "tree_struct": {
                    "max_depth": args.max_depth,
                    "n_bins": args.n_bins,
                    "min_data_in_leaf": args.min_data_in_leaf,
                    "par_th": args.par_th,
                    "grow_policy": args.grow_policy,
                },
                "tree_optimizer": {
                    "params": tree_params,
                    "policy_optimizer": {
                        "policy_algo": args.policy_algo,
                        "policy_lr": args.policy_lr,
                        # Adam optimizer
                        "policy_beta_1": args.policy_beta_1,
                        "policy_beta_2": args.policy_beta_2,
                        "policy_eps": args.policy_eps,
                        "policy_shrinkage": args.policy_shrinkage,
                    },
                    "value_optimizer": {
                        "value_algo": args.value_algo,
                        "value_lr": args.value_lr,
                        "value_beta_1": args.value_beta_1,
                        "value_beta_2": args.value_beta_2,
                        "value_eps": args.value_eps,
                        "value_shrinkage": args.value_shrinkage,
                    },
                    "cost_optimizer": {
                        "cost_algo": args.cost_algo,
                        "cost_lr": args.cost_lr,
                        "cost_beta_1": args.cost_beta_1,
                        "cost_beta_2": args.cost_beta_2,
                        "cost_eps": args.cost_eps,
                        "cost_shrinkage": args.cost_shrinkage,
                    },
                },
            },
            "fixed_std": args.fixed_std,
            "log_std_lr": args.log_std_lr,
            "learning_rate": args.learning_rate,
            "min_log_std_lr": args.min_log_std_lr,
            "device": args.device,
            "seed": args.seed,
            "verbose": args.verbose,
            "label_noise_prob": args.label_noise_prob,
        }
    elif args.algo_type == 'ppo_lag_gbrl':
        # PPO-Lag (GBT) combines reward and cost into a single Lagrangian
        # gradient, so the trees have one objective and no label routing
        tree_params['n_objs'] = 1
        tree_params['lambda_objs'] = [1.0]
        algo_kwargs = {
            "clip_range": args.clip_range,
            "clip_range_vf": args.clip_range_vf,
            "normalize_advantage": args.normalize_advantage,
            "target_kl": args.target_kl,
            "n_epochs": args.n_epochs,
            "max_policy_grad_norm": args.max_policy_grad_norm,
            "max_value_grad_norm": args.max_value_grad_norm,
            "max_cost_grad_norm": args.max_cost_grad_norm,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "cf_coef": args.cf_coef,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "gae_lambda": args.gae_lambda,
            "gamma": args.gamma,
            "total_n_steps": args.total_n_steps,
            "policy_kwargs": args.policy_kwargs if args.policy_kwargs is not None else {
                "log_std_init": args.log_std_init,
                "shared_tree_struct": args.shared_tree_struct,
                "tree_struct": {
                    "max_depth": args.max_depth,
                    "n_bins": args.n_bins,
                    "min_data_in_leaf": args.min_data_in_leaf,
                    "par_th": args.par_th,
                    "grow_policy": args.grow_policy,
                },
                "tree_optimizer": {
                    "params": tree_params,
                    "policy_optimizer": {
                        "policy_algo": args.policy_algo,
                        "policy_lr": args.policy_lr,
                        "policy_beta_1": args.policy_beta_1,
                        "policy_beta_2": args.policy_beta_2,
                        "policy_eps": args.policy_eps,
                        "policy_shrinkage": args.policy_shrinkage,
                    },
                    "value_optimizer": {
                        "value_algo": args.value_algo,
                        "value_lr": args.value_lr,
                        "value_beta_1": args.value_beta_1,
                        "value_beta_2": args.value_beta_2,
                        "value_eps": args.value_eps,
                        "value_shrinkage": args.value_shrinkage,
                    },
                    "cost_optimizer": {
                        "cost_algo": args.cost_algo,
                        "cost_lr": args.cost_lr,
                        "cost_beta_1": args.cost_beta_1,
                        "cost_beta_2": args.cost_beta_2,
                        "cost_eps": args.cost_eps,
                        "cost_shrinkage": args.cost_shrinkage,
                    },
                },
            },
            "fixed_std": args.fixed_std,
            "log_std_lr": args.log_std_lr,
            "learning_rate": args.learning_rate,
            "min_log_std_lr": args.min_log_std_lr,
            "device": args.device,
            "seed": args.seed,
            "verbose": args.verbose,
            "cost_limit": args.cost_limit,
            "lagrangian_multiplier_init": args.lagrangian_multiplier_init,
            "lambda_lr": args.lambda_lr,
            "lambda_optimizer": args.lambda_optimizer,
            "lagrangian_upper_bound": args.lagrangian_upper_bound,
            "label_mask": args.label_mask,
        }
    elif args.algo_type == 'ppo_lag':
        from policies.cost_actor_critic import CostActorCriticPolicy
        policy = CostActorCriticPolicy
        algo_kwargs = {
            "policy": policy,
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "clip_range_vf": args.clip_range_vf,
            "clip_range_cf": args.clip_range_cf,
            "normalize_advantage": args.normalize_advantage,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "max_grad_norm": args.max_grad_norm,
            "use_sde": args.use_sde,
            "sde_sample_freq": args.sde_sample_freq,
            "stats_window_size": args.stats_window_size,
            "policy_kwargs": args.policy_kwargs,
            "verbose": args.verbose,
            "seed": args.seed,
            "device": args.device,
            "cost_limit": args.cost_limit,
            "lagrangian_multiplier_init": args.lagrangian_multiplier_init,
            "lambda_lr": args.lambda_lr,
            "lambda_optimizer": args.lambda_optimizer,
            "lagrangian_upper_bound": args.lagrangian_upper_bound,
            "cf_coef": args.cf_coef,
            "label_mask": args.label_mask,
        }
    elif args.algo_type == 'ipo':
        from policies.cost_actor_critic import CostActorCriticPolicy
        policy = CostActorCriticPolicy
        algo_kwargs = {
            "policy": policy,
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "clip_range_vf": args.clip_range_vf,
            "clip_range_cf": args.clip_range_cf,
            "normalize_advantage": args.normalize_advantage,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "max_grad_norm": args.max_grad_norm,
            "use_sde": args.use_sde,
            "sde_sample_freq": args.sde_sample_freq,
            "stats_window_size": args.stats_window_size,
            "policy_kwargs": args.policy_kwargs,
            "verbose": args.verbose,
            "seed": args.seed,
            "device": args.device,
            "cost_limit": args.cost_limit,
            "kappa": args.kappa,
            "penalty_max": args.penalty_max,
            "label_mask": args.label_mask,
        }
    elif args.algo_type == 'cup':
        from policies.cost_actor_critic import CostActorCriticPolicy
        policy = CostActorCriticPolicy
        algo_kwargs = {
            "policy": policy,
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "clip_range_vf": args.clip_range_vf,
            "clip_range_cf": args.clip_range_cf,
            "normalize_advantage": args.normalize_advantage,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "max_grad_norm": args.max_grad_norm,
            "use_sde": args.use_sde,
            "sde_sample_freq": args.sde_sample_freq,
            "stats_window_size": args.stats_window_size,
            "policy_kwargs": args.policy_kwargs,
            "verbose": args.verbose,
            "seed": args.seed,
            "device": args.device,
            "cost_limit": args.cost_limit,
            "lagrangian_multiplier_init": args.lagrangian_multiplier_init,
            "lambda_lr": args.lambda_lr,
            "lambda_optimizer": args.lambda_optimizer,
            "lagrangian_upper_bound": args.lagrangian_upper_bound,
            "cf_coef": args.cf_coef,
            "cup_target_kl": args.cup_target_kl,
            "label_mask": args.label_mask,
        }
    elif args.algo_type == 'cpo':
        from policies.cost_actor_critic import CostActorCriticPolicy
        policy = CostActorCriticPolicy
        algo_kwargs = {
            "policy": policy,
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "normalize_advantage": args.normalize_advantage,
            "target_kl": args.target_kl,
            "use_sde": args.use_sde,
            "sde_sample_freq": args.sde_sample_freq,
            "stats_window_size": args.stats_window_size,
            "policy_kwargs": args.policy_kwargs,
            "verbose": args.verbose,
            "seed": args.seed,
            "device": args.device,
            "n_critic_updates": args.n_critic_updates,
            "cost_limit": args.cost_limit,
            "cg_max_steps": args.cg_max_steps,
            "cg_damping": args.cg_damping,
            "line_search_shrinking_factor": args.line_search_shrinking_factor,
            "line_search_max_iter": args.line_search_max_iter,
            "label_mask": args.label_mask,
        }
    return algo_kwargs
