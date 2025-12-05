import pickle

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from train import train_model, tune_hyperparams, visualize_trained_model
from diagnostics import plot_from_csv
from scenarios import standard_parking_scenario, standard_car, go_to_goal_scenario
from parking_env import ParkingEnv
from train import make_vec_env
from reward_functions import standard_parking_reward, go_to_goal_reward
from stable_baselines3.common.vec_env import VecNormalize


def main():

    # Environment parameters
    ENV_ARGS = {
        "car_params": standard_car(),
        "env_params": go_to_goal_scenario(),
        "reward_function": go_to_goal_reward,
        "timestep": 0.1,
    }

    # Parameters for the vectorized environment
    VEC_ENV_ARGS = {
        "env_cls": ParkingEnv,
        "env_kwargs": ENV_ARGS,
        "max_episode_steps": 500,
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
    SCENARIO_NAME = "go_to_goal"
    MODEL_PATH = f"models/{SCENARIO_NAME}/trained_model.zip"
    VECNORMALIZE_STATS_PATH = f"models/{SCENARIO_NAME}/vecnormalize_stats.pkl"
    HYPERPARAMS_PATH = f"hyperparams/{SCENARIO_NAME}/best_hyperparams.pkl"
    TUNING_LOG_DIR = f"logs/{SCENARIO_NAME}/tuning"
    TRAINING_LOG_DIR = f"logs/{SCENARIO_NAME}/training"

    # Control which stages to run
    TUNE = False
    TRAIN = True
    PLOT = True
    EVALUATE = True
    # VISUALIZE = False

    if TUNE:
        hyperparams = tune_hyperparams(
            env_factory=make_vec_env,
            env_args=VEC_ENV_ARGS,
            num_eval_episodes=5,
            timesteps_per_trial=100_000,
            num_trials=20,
            log_base_dir=TUNING_LOG_DIR,
        )

        with open(HYPERPARAMS_PATH, "wb") as f:
            pickle.dump(hyperparams, f)

    if TRAIN:
        # with open(HYPERPARAMS_PATH, "rb") as f:
        #     hyperparams = pickle.load(f)

        training_env = make_vec_env(**VEC_ENV_ARGS)

        train_model(
            env=training_env,
            # hyperparams=hyperparams,
            hyperparams={},
            log_dir=TRAINING_LOG_DIR,
            model_save_path=MODEL_PATH,
            total_timesteps=50_000,
        )

        if isinstance(training_env, VecNormalize):
            training_env.save(VECNORMALIZE_STATS_PATH)
            print(f"Saved VecNormalize stats to {VECNORMALIZE_STATS_PATH}")

    if PLOT:
        plot_from_csv(
            TRAINING_LOG_DIR + "/progress.csv",
        )

    if EVALUATE:
        eval_env = VecNormalize.load(
            VECNORMALIZE_STATS_PATH, make_vec_env(**VEC_ENV_ARGS)
        )
        eval_env.training = False  # set to eval mode
        eval_env.norm_reward = False  # do not normalize rewards during evaluation

        model = PPO.load(MODEL_PATH, device="cpu")

        model_reward, std_reward = evaluate_policy(
            model,
            env=eval_env,
            n_eval_episodes=NUM_EVAL_EPISODES,
            render=False,
        )

        print(
            f"Mean reward over {NUM_EVAL_EPISODES} episodes: {model_reward} +/- {std_reward}"
        )

    # if VISUALIZE:
    #     viz_env = ParkingEnv(
    #         **ENV_ARGS,
    #         **RENDER_ARGS,
    #     )

    #     visualize_trained_model(viz_env, MODEL_PATH, step=False, debug=False)


if __name__ == "__main__":
    main()
