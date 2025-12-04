import pickle

from stable_baselines3.common.evaluation import evaluate_policy
from train import train_model, tune_hyperparams, visualize_trained_model
from diagnostics import plot_from_csv
from scenarios import standard_parking_scenario, standard_car
from parking_env import ParkingEnv
from train import make_subproc_env
from reward_functions import standard_parking_reward


def tune_regular_parking_agent():
    env_params = standard_parking_scenario()
    car_params = standard_car()

    env_args = {
        "env_cls": ParkingEnv,
        "num_envs": 8,
        "max_episode_steps": 500,
        "car_params": car_params,
        "env_params": env_params,
        "reward_function": standard_parking_reward,
        "timestep": 0.1,
    }

    hyperparams = tune_hyperparams(
        env_factory=make_subproc_env,
        env_args=env_args,
        num_eval_episodes=5,
        timesteps_per_trial=100_000,
        num_trials=20,
        log_base_dir="logs/regular_parking/tuning",
    )

    with open("logs/regular_parking/tuning/best_hyperparams.pkl", "wb") as f:
        pickle.dump(hyperparams, f)


def train_regular_parking_agent():
    env_params = standard_parking_scenario()
    car_params = standard_car()

    env = make_subproc_env(
        env_cls=ParkingEnv,
        num_envs=8,
        max_episode_steps=500,
        car_params=car_params,
        env_params=env_params,
        reward_function=standard_parking_reward,
        timestep=0.1,
    )

    with open("logs/regular_parking/tuning/best_hyperparams.pkl", "rb") as f:
        hyperparams = pickle.load(f)

    train_model(
        env=env,
        hyperparams=hyperparams,
        log_dir="logs/regular_parking/training",
        model_save_path="models/regular_parking/trained_model.zip",
        total_timesteps=500_000,
    )

    env.close()


def visualize_regular_parking_agent():
    car_params = standard_car()
    env_params = standard_parking_scenario()
    env = ParkingEnv(
        car_params=car_params,
        env_params=env_params,
        render_mode="human",
        reward_function=standard_parking_reward,
        timestep=0.1,
    )

    visualize_trained_model(
        env, "models/regular_parking/trained_model.zip", step=True, debug=True
    )


if __name__ == "__main__":
    # tune_regular_parking_agent()
    # train_regular_parking_agent()
    visualize_regular_parking_agent()
