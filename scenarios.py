import math
from typing import Callable

import numpy as np
from parking_env import CarParams, EnvironmentParams, ParkingEnv
from shapely.geometry import Point
from geom_utils import make_rectangle
from reward_functions import standard_parking_reward


# Pre-made Scenarios


def standard_parking_scenario() -> EnvironmentParams:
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
        pos_tolerance=0.1,
        orient_tolerance=math.radians(5),
        veloc_tolerance=0.1,
        initial_position_bounds=make_rectangle(
            Point(0, 0), Point(env_width - parking_stall_height, 20)
        ),
    )

    return env_params


def go_to_goal_scenario() -> EnvironmentParams:
    env_params = EnvironmentParams(
        env_width=30,
        env_height=30,
        desired_position=Point(20, 20),
        desired_orientation=0.0,
        obstacles=[],
        pos_tolerance=5.0,
        orient_tolerance=math.radians(180.0),
        veloc_tolerance=np.inf,
        initial_position_bounds=make_rectangle(Point(0, 0), Point(6, 6)),
        initial_orientation_bounds=(math.radians(0), math.radians(0)),
    )

    return env_params


# Pre-made Vehicles


def standard_car() -> CarParams:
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
    return car_params


# Visualization


def visualize_scenario(
    car_fcn: Callable[[], CarParams], env_fcn: Callable[[], EnvironmentParams]
) -> None:
    car_params = car_fcn()
    env_params = env_fcn()
    env = ParkingEnv(
        car_params=car_params,
        env_params=env_params,
        reward_function=standard_parking_reward,  # doesn't matter
        timestep=0.1,  # doesn't matter
        render_mode="human",
        render_in_original_frame=True,
        show_lidar_rays=True,
        show_initial_position_bounds=True,
    )
    env.reset()
    env.render()

    input("Press Enter to close the visualization...")


if __name__ == "__main__":
    visualize_scenario(standard_car, go_to_goal_scenario)
