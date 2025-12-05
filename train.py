import os
import pickle
import time
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from diagnostics import plot_from_csv
from scenarios import perpendicular_parking_scenario, standard_car, go_to_goal_scenario
from parking_env import ParkingEnv
from reward_functions import perpendicular_parking_reward, go_to_goal_reward
from gymnasium import Env
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.logger import configure

# Environment params
SCENARIO = perpendicular_parking_scenario("easy")
CAR = standard_car("parking")
REWARD_FCN = perpendicular_parking_reward
TIMESTEP = 0.1  # seconds

# Training params
MAX_TIME = 30.0  # seconds
MAX_EPISODE_STEPS = int(MAX_TIME / TIMESTEP)
TRAINING_HYPERPARAMS: dict[str, Any] = {
    "learning_rate": 0.0001,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.1,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}
TRAINING_TIMESTEPS = 100_000
TRAIN_EXISTING_MODEL = True

# Evaluation params
EVAL_EPISODES = 1
RENDER = True

# Filepaths
SCENARIO_NAME = "perp_parking/phase_5/"
INPUT_MODEL_DIR = f"models/perp_parking/phase_4/"
OUTPUT_MODEL_DIR = f"models/{SCENARIO_NAME}/"
LOG_DIR = f"training_logs/{SCENARIO_NAME}/"

# Actions to take
TRAIN = False
EVALUATE = False
PLOT = False
# TRAIN = True
EVALUATE = True
# PLOT = True

# ------------------------------
# Create vectorized environments
# ------------------------------
training_env = DummyVecEnv(
    [
        lambda: Monitor(
            TimeLimit(
                ParkingEnv(
                    env_params=SCENARIO,
                    car_params=CAR,
                    reward_function=REWARD_FCN,
                    timestep=TIMESTEP,
                ),
                MAX_EPISODE_STEPS,
            )
        )
    ]
)
# training_env_norm = VecNormalize(training_env, norm_obs=True, norm_reward=True)

eval_env = DummyVecEnv(
    [
        lambda: Monitor(
            TimeLimit(
                ParkingEnv(
                    env_params=SCENARIO,
                    car_params=CAR,
                    reward_function=REWARD_FCN,
                    timestep=TIMESTEP,
                    render_mode="human",
                ),
                MAX_EPISODE_STEPS,
            )
        )
    ]
)


# ---------------
# Train the agent
# ---------------

if TRAIN:

    if TRAIN_EXISTING_MODEL:
        print(f"Training existing model from {INPUT_MODEL_DIR}...")
        training_env_norm = VecNormalize.load(
            INPUT_MODEL_DIR + "vecnormalize.pkl", training_env
        )
        training_model = PPO.load(
            INPUT_MODEL_DIR + "model.zip",
            env=training_env_norm,
            device="cpu",
            custom_objects=TRAINING_HYPERPARAMS,
        )
    else:
        print("Training new model...")
        training_env_norm = VecNormalize(training_env, norm_obs=True, norm_reward=True)
        training_model = PPO(
            "MlpPolicy", training_env_norm, device="cpu", **TRAINING_HYPERPARAMS
        )

    training_model.set_logger(configure(LOG_DIR, ["stdout", "csv"]))

    # Train the model
    start = time.time()
    training_model.learn(total_timesteps=TRAINING_TIMESTEPS)
    end = time.time()
    print(f"Training finished in {end - start:.2f} seconds")

    # Save the model and VecNormalize stats
    training_model.save(OUTPUT_MODEL_DIR + "model.zip")
    training_env_norm.save(OUTPUT_MODEL_DIR + "vecnormalize.pkl")


# ------------------
# Evaluate the agent
# ------------------

if EVALUATE:
    print("Evaluating model...")

    # Load the trained model
    eval_model = PPO.load(OUTPUT_MODEL_DIR + "model.zip", device="cpu")

    # Load the VecNormalize stats
    eval_env_norm = VecNormalize.load(OUTPUT_MODEL_DIR + "vecnormalize.pkl", eval_env)
    eval_env_norm.training = False  # set to eval mode
    eval_env_norm.norm_reward = False  # do not normalize rewards during evaluation

    # Evaluate the model
    mean_reward, std_reward = evaluate_policy(
        eval_model,
        env=eval_env_norm,
        n_eval_episodes=EVAL_EPISODES,
        render=RENDER,
    )

    print(f"Mean reward over {EVAL_EPISODES} episodes: {mean_reward} +/- {std_reward}")

    input("Press Enter to continue...")


# ------------
# Plot results
# ------------

if PLOT:
    print(f"Plotting results from {LOG_DIR}...")
    plot_from_csv(
        LOG_DIR + "/progress.csv",
    )
