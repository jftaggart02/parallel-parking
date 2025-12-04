import pickle

from train import train_model, tune_hyperparams
from diagnostics import plot_from_csv
from scenarios import make_regular_parking_scenario
from env import make_vec_parking_env


def tune_regular_parking_agent():
    car_params, env_params = make_regular_parking_scenario()

    env_args = {
        "num_envs": 8,
        "max_episode_steps": 500,
        "car_params": car_params,
        "env_params": env_params,
    }

    hyperparams = tune_hyperparams(
        env_factory=make_vec_parking_env,
        env_args=env_args,
        num_eval_episodes=5,
        timesteps_per_trial=100_000,
        num_trials=20,
        log_base_dir="logs/regular_parking/tuning",
    )

    with open("logs/regular_parking/tuning/best_hyperparams.pkl", "wb") as f:
        pickle.dump(hyperparams, f)


if __name__ == "__main__":
    tune_regular_parking_agent()
