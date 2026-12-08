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
# Portions of this file are adapted from Stable-Baselines3
# (https://github.com/DLR-RM/stable-baselines3), Copyright (c) 2019 Antonin Raffin,
# licensed under the MIT License (see LICENSES/SB3-MIT-LICENSE). Modified by NVIDIA.
#
# Portions of this file are adapted from SB3-Contrib
# (https://github.com/Stable-Baselines-Team/stable-baselines3-contrib),
# Copyright (c) 2020 Stable-Baselines Team, licensed under the MIT License
# (see LICENSES/SB3-CONTRIB-MIT-LICENSE). Modified by NVIDIA.
##############################################################################

import os
from typing import Optional, Union

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import VecEnv, sync_envs_normalization

from utils.safety import evaluate_policy as evaluate_policy_safety


class SafetyEvalCallback(EvalCallback):
    """
    Callback for evaluating an agent, also tracking episode costs.

    .. warning::

      When using multiple environments, each call to  ``env.step()``
      will effectively correspond to ``n_envs`` steps.
    """
    def __init__(
        self,
        eval_env: Union[gym.Env, VecEnv],
        callback_on_new_best: Optional[BaseCallback] = None,
        callback_after_eval: Optional[BaseCallback] = None,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
    ):
        super().__init__(eval_env, callback_on_new_best, callback_after_eval,
                         n_eval_episodes, eval_freq, log_path, best_model_save_path, 
                         deterministic, render, verbose, warn)
        self.best_mean_cost = np.inf
        self.evaluations_costs = []

    def _update_video_prefix(self):
        """Update VecVideoRecorder name_prefix with current training step and reset step_id
        so the video trigger fires fresh at the start of each evaluation."""
        from stable_baselines3.common.vec_env import VecVideoRecorder
        env = self.eval_env
        while env is not None:
            if isinstance(env, VecVideoRecorder):
                # Replace the step number in the prefix
                base = env.name_prefix.rsplit('_step', 1)[0]
                env.name_prefix = f"{base}_step{self.num_timesteps}"
                # Reset step_id so the trigger fires again for this eval
                env.step_id = 0
                break
            env = getattr(env, 'venv', None)
    
    def _on_step(self) -> bool:
        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Sync training and eval env if there is VecNormalize
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see the EvalCallback documentation "
                        "and warning above."
                    ) from e

            # Update video recorder prefix with training step so filenames are meaningful
            self._update_video_prefix()

            # Reset success rate buffer
            self._is_success_buffer = []

            episode_rewards, episode_costs, episode_lengths, episode_original_rewards, episode_max_queued, episode_max_wait = evaluate_policy_safety(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._log_success_callback,
            )

            if self.log_path is not None:
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_costs.append(episode_costs)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    costs=self.evaluations_costs,
                    ep_lengths=self.evaluations_length,
                    **kwargs,
                )

            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_cost, std_cost = np.mean(episode_costs), np.std(episode_costs)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            mean_original_reward = np.mean(episode_original_rewards) if episode_original_rewards else mean_reward
            mean_max_queued = np.mean(episode_max_queued) if episode_max_queued else 0
            mean_max_wait = np.mean(episode_max_wait) if episode_max_wait else 0.0
            self.last_mean_reward = mean_reward

            if self.verbose >= 1:
                print(f"Eval num_timesteps={self.num_timesteps}, " f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}, episode_cost={mean_cost:.2f} +/- {std_cost:.2f}")
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")
                print(f"Original reward: {mean_original_reward:.2f}, Max queued: {mean_max_queued:.1f}, Max wait: {mean_max_wait:.1f}")
            # Add to current Logger
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/mean_cost", float(mean_cost))
            self.logger.record("eval/mean_ep_length", mean_ep_length)
            self.logger.record("eval/mean_original_reward", float(mean_original_reward))
            self.logger.record("eval/mean_max_queued", float(mean_max_queued))
            self.logger.record("eval/mean_max_wait", float(mean_max_wait))

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                self.logger.record("eval/success_rate", success_rate)

            # Dump log so the evaluation results are printed with the correct timestep
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = mean_reward
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()
            
            if mean_cost < self.best_mean_cost:
                if self.verbose >= 1:
                    print("New best mean cost!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_cost = mean_cost
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training
