import pickle

from stable_baselines3.common.evaluation import evaluate_policy
from train import train_model, tune_hyperparams, visualize_trained_model
from diagnostics import plot_from_csv
from scenarios import standard_parking_scenario, standard_car
from parking_env import ParkingEnv
from train import make_training_env
from reward_functions import standard_parking_reward


def main():

    # Environment parameters to keep constant over tuning/training/evaluation/visualization
    ENV_ARGS = {
        "car_params": standard_car(),
        "env_params": standard_parking_scenario(),
        "reward_function": standard_parking_reward,
        "timestep": 0.1,
    }

    # Parameters for the vectorized tuning and training environment only
    TRAINING_ARGS = {
        "env_cls": ParkingEnv,
        "env_kwargs": ENV_ARGS,
        "num_envs": 8,
        "max_episode_steps": 200,
    }

    # Parameters for evaluation only
    NUM_EVAL_EPISODES = 20

    # Parameters for visualization only
    RENDER_ARGS = {
        "render_mode": "human",
        "render_in_original_frame": True,
        "show_lidar_rays": True,
    }

    # Filepaths
    MODEL_SAVE_PATH = "models/regular_parking/trained_model.zip"
    HYPERPARAMS_SAVE_PATH = "hyperparams/regular_parking/best_hyperparams.pkl"
    TUNING_LOG_DIR = "logs/regular_parking/tuning"
    TRAINING_LOG_DIR = "logs/regular_parking/training"

    # Control which stages to run
    TUNE = False
    TRAIN = False
    PLOT = False
    EVALUATE = False
    VISUALIZE = True

    if TUNE:
        hyperparams = tune_hyperparams(
            env_factory=make_training_env,
            env_args=TRAINING_ARGS,
            num_eval_episodes=5,
            timesteps_per_trial=100_000,
            num_trials=20,
            log_base_dir=TUNING_LOG_DIR,
        )

        with open(HYPERPARAMS_SAVE_PATH, "wb") as f:
            pickle.dump(hyperparams, f)

    if TRAIN:
        with open(HYPERPARAMS_SAVE_PATH, "rb") as f:
            hyperparams = pickle.load(f)

        training_env = make_training_env(**TRAINING_ARGS)

        train_model(
            env=training_env,
            hyperparams=hyperparams,
            log_dir=TRAINING_LOG_DIR,
            model_save_path=MODEL_SAVE_PATH,
            total_timesteps=500_000,
        )

    if PLOT:
        plot_from_csv(
            TRAINING_LOG_DIR,
        )

    if EVALUATE:
        eval_env = ParkingEnv(
            **ENV_ARGS,
        )

        model_reward, std_reward = evaluate_policy(
            model_path=MODEL_SAVE_PATH,
            env=eval_env,
            n_eval_episodes=NUM_EVAL_EPISODES,
            render=False,
        )

        print(
            f"Mean reward over {NUM_EVAL_EPISODES} episodes: {model_reward} +/- {std_reward}"
        )

    if VISUALIZE:
        viz_env = ParkingEnv(
            **ENV_ARGS,
            **RENDER_ARGS,
        )

        visualize_trained_model(viz_env, MODEL_SAVE_PATH, step=True, debug=True)


if __name__ == "__main__":
    main()
