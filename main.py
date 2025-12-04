import math
import pickle
from typing import Any

from train import train_model, tune_hyperparams
from diagnostics import plot_from_csv
from env import CarParams, EnvironmentParams, make_vec_parking_env
from utils import make_rectangle, Point


def tune_regular_parking_agent():
    env_width = 20.0
    env_height = 20.0
    parking_stall_width = 5.0
    parking_stall_height = 8.0

    obstacles = [
        make_rectangle(
            Point(env_width - parking_stall_height, 0),
            Point(env_width, (env_height - parking_stall_width) / 2),
        ),
        make_rectangle(
            Point(
                env_width - parking_stall_height,
                env_height - (env_height - parking_stall_width) / 2,
            ),
            Point(env_width, env_height),
        ),
    ]

    env_params = EnvironmentParams(
        env_width=20,
        env_height=20,
        desired_position=Point(16, 10),
        desired_orientation=0.0,
        obstacles=obstacles,
        timestep=0.1,
        pos_tolerance=0.1,
        orient_tolerance=math.radians(5),
    )

    car_params = CarParams(
        length=4.5,
        width=1.7,
        front_axle_offset=1.75,
        rear_axle_offset=1.75,
        speed_range=(-4.5, 6.7),
        max_accel=1.0,
        max_steering_angle=math.radians(45),
        max_steering_rate=math.radians(45),
        lidar_range=15.0,
        num_lidar_meas=10,
        wheel_radius=0.3,
        wheel_thickness=0.2,
    )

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
