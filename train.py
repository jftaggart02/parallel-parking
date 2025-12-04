import time
import os
from typing import Any, Callable

import optuna
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.evaluation import evaluate_policy
from gymnasium import Env
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
import gymnasium as gym


def make_training_env(
    env_cls: type[Env],
    env_kwargs: dict[str, Any] | None = None,
    num_envs: int = 8,
    max_episode_steps: int | None = None,
) -> SubprocVecEnv:
    """Make a training environment with:
    - SubprocVecEnv for parallel environments
    - Monitor wrapper for episode statistics
    - TimeLimit wrapper for maximum episode steps

    Args
    ----
        env_cls: type[Env]
            The environment class to instantiate.
        env_kwargs: dict[str, Any] | None
            Keyword arguments passed to the environment constructor
        num_envs: int
            Number of parallel environment instances
        max_episode_steps: int | None
            Maximum number of steps per episode. If None, no limit is applied.

    Returns
    -------
        SubprocVecEnv
            The vectorized environment instance
    """

    def make_env() -> gym.Env:
        if max_episode_steps is not None:
            return Monitor(
                TimeLimit(
                    env_cls(**(env_kwargs or {})), max_episode_steps=max_episode_steps
                )
            )
        else:
            return Monitor(env_cls(**(env_kwargs or {})))

    return SubprocVecEnv([make_env for _ in range(num_envs)])


def sample_hyperparams(trial: optuna.trial.Trial) -> dict[str, Any]:
    """Sample PPO hyperparameters.

    Args
    ----
        trial: optuna.trial.Trial
            The trial to sample for.

    Returns
    -------
        hyperparams: dict[str, Any]
            A dictionary of sampled hyperparameters.
    """
    return {
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256, 512]),
        "clip_range": trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3]),
        "ent_coef": trial.suggest_categorical("ent_coef", [0.0, 0.0001, 0.001, 0.01]),
        # "gae_lambda": trial.suggest_float("gae_lambda", 0.9, 1.0),
        # "gamma": trial.suggest_float("gamma", 0.8, 0.9997),
        "learning_rate": trial.suggest_categorical(
            "learning_rate", [3e-6, 3e-5, 3e-4, 3e-3]
        ),
        "n_epochs": trial.suggest_categorical(
            "n_epochs", [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]
        ),
        "n_steps": trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096]),
        # "normalize_advantage": trial.suggest_categorical(
        #     "normalize_advantage", [True, False]
        # ),
        # "target_kl": trial.suggest_float("target_kl", 0.003, 0.03),
        "vf_coef": trial.suggest_categorical("vf_coef", [0.5, 1.0]),
    }


def tune_hyperparams(
    env_factory: Callable[..., VecEnv],
    env_args: dict[str, Any] | None,
    num_eval_episodes: int,
    timesteps_per_trial: int,
    num_trials: int,
    log_base_dir: str | None,
) -> dict[str, Any]:
    """Tune PPO hyperparameters for the provided environment.

    Args
    ----
        env_factory: Callable[..., VecEnv]
            A callable that returns an vectorized environment instance.
        env_args: dict[str, Any] | None
            Optional arguments to pass to the env_factory.
        num_eval_episodes: int
            The number of evaluation episodes to run for each trial.
        timesteps_per_trial: int
            The number of training timesteps to run for each trial.
        num_trials: int
            The number of trials to run.
        log_base_dir: str | None
            The base directory to save logs to. If None, logging is only to stdout.

    Returns:
        The best hyperparameters found by Optuna as a dict.
    """

    def objective(trial: optuna.trial.Trial):

        # Randomly sample hyperparameters for this trial
        params = sample_hyperparams(trial)

        # Create the environment and model
        env = env_factory(**(env_args or {}))
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            device="cpu",
            **params,
        )

        # Configure logging
        if log_base_dir is not None:
            trial_log_dir = os.path.join(log_base_dir, f"trial_{trial.number}")
            os.makedirs(trial_log_dir, exist_ok=True)
            model.set_logger(configure(trial_log_dir, ["stdout", "csv"]))
        else:
            model.set_logger(configure(None, ["stdout"]))

        # Train and evaluate the model
        model.learn(total_timesteps=timesteps_per_trial)
        mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=num_eval_episodes)

        env.close()

        # return value to maximize
        print(f"Trial {trial.number} mean reward: {mean_reward}")
        return mean_reward

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=num_trials)
    return study.best_trial.params


def train_model(
    env: VecEnv,
    hyperparams: dict[str, Any],
    log_dir: str,
    model_save_path: str,
    total_timesteps: int,
) -> None:
    """Train PPO on the given environment with given hyperparameters.

    Args
    ----
        env: VecEnv
            The environment (vectorized environment) to train on.
        hyperparams: dict[str, Any]
            The hyperparameters to use for training.
        log_dir: str
            The directory to save training logs to.
        model_save_path: str
            The path to save the trained model to.
        total_timesteps: int
            The total number of timesteps to train for.
    """

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        device="cpu",
        **hyperparams,
    )
    model.set_logger(configure(log_dir, ["stdout", "csv"]))

    print("\n===== Training PPO... =====")
    start = time.time()
    model.learn(total_timesteps=total_timesteps)
    end = time.time()
    print(f"Training finished in {end - start:.2f} seconds")

    # Save model for later use
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")


def visualize_trained_model(
    env: Env, model_path: str, step: bool = False, debug: bool = False
) -> None:
    """Visualize a trained PPO model in the given environment.

    Args
    ----
        env: Env
            The environment to visualize the model in.
        model_path: str
            The path to the trained model.
        step: bool
            If True, wait for user input between each step.
        debug: bool
            If True, print debug information during visualization.
    """

    model = PPO.load(model_path, env=env, device="cpu")

    obs, _ = env.reset()
    done = False
    env.render()

    input("Press Enter to start visualization...")

    reward_total = 0.0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        reward_total += float(reward)
        if step:
            input("Press Enter for next step...")
            if debug:
                print(f"action: {action}, obs: {obs}, reward: {reward}, done: {done}")
        env.render()

    print(f"Total episode reward: {reward_total}")

    input("Press Enter to exit visualization...")
