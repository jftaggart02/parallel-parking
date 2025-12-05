import math
from typing import Callable, Literal

import numpy as np
from parking_env import CarParams, EnvironmentParams, ParkingEnv
from shapely.geometry import Point
from geom_utils import make_rectangle, get_car_polygon
from reward_functions import standard_parking_reward


# Pre-made Scenarios


def go_to_goal_scenario() -> EnvironmentParams:
    env_params = EnvironmentParams(
        env_width=30,
        env_height=30,
        desired_position=Point(25, 25),
        desired_orientation=0.0,
        obstacles=[],
        pos_tolerance=4.0,
        orient_tolerance=math.radians(180.0),
        veloc_tolerance=np.inf,
        initial_position_bounds=make_rectangle(Point(2, 2), Point(8, 8)),
        initial_orientation_bounds=(math.radians(0), math.radians(0)),
    )

    return env_params


def perpendicular_parking_scenario(
    mode: Literal["standard", "easy"] = "standard",
) -> EnvironmentParams:
    standard_car_width = 1.83
    standard_car_length = 4.57
    if mode == "standard":
        parking_stall_width = 2.6
        parking_stall_height = 5.5
    elif mode == "easy":
        parking_stall_width = 2.74
        parking_stall_height = 6.1
    else:
        raise ValueError(f"Unknown mode '{mode}' for standard_parking_scenario")

    width_buffer = 0.5 * (parking_stall_width - standard_car_width)
    height_buffer = 0.5 * (parking_stall_height - standard_car_length)
    lane_width = 7.32

    env_width = 2 * parking_stall_height + lane_width
    env_height = 9 * parking_stall_width

    obstacles = [
        make_rectangle(
            Point(0, 0),
            Point(parking_stall_height - height_buffer, env_height),
        ),
        make_rectangle(
            Point(parking_stall_height + lane_width + height_buffer, 0),
            Point(env_width, 4 * parking_stall_width - width_buffer),
        ),
        make_rectangle(
            Point(
                parking_stall_height + lane_width + height_buffer,
                5 * parking_stall_width + width_buffer,
            ),
            Point(env_width, env_height),
        ),
    ]

    env_params = EnvironmentParams(
        env_width=env_width,
        env_height=env_height,
        desired_position=Point(
            parking_stall_height + lane_width + parking_stall_height / 2,
            4.5 * parking_stall_width,
        ),
        desired_orientation=0.0,
        obstacles=obstacles,
        pos_tolerance=0.1,
        orient_tolerance=math.radians(5),
        veloc_tolerance=0.1,
        initial_position_bounds=make_rectangle(
            Point(parking_stall_height, 0),
            Point(
                env_width - parking_stall_height,
                4 * parking_stall_width - width_buffer,
            ),
        ),
        initial_orientation_bounds=(math.radians(90), math.radians(90)),
    )

    return env_params


def parallel_parking_scenario(
    mode: Literal["easy", "standard"] = "standard",
) -> EnvironmentParams:
    standard_car_width = 1.83
    standard_car_length = 4.57

    if mode == "easy":
        parking_stall_height = 7.92
        parking_stall_width = 2.74
    elif mode == "standard":
        parking_stall_height = 7.0
        parking_stall_width = 2.62
    else:
        raise ValueError(f"Unknown mode '{mode}' for parallel_parking_scenario")

    width_buffer = 0.5 * (parking_stall_width - standard_car_width)
    height_buffer = 0.5 * (parking_stall_height - standard_car_length)
    lane_width = 7.32

    env_width = 2 * parking_stall_width + lane_width
    env_height = 5 * parking_stall_height

    obstacles = [
        make_rectangle(
            Point(0, 0),
            Point(parking_stall_width - width_buffer, env_height),
        ),
        make_rectangle(
            Point(parking_stall_width + lane_width + width_buffer, 0),
            Point(env_width, 2 * parking_stall_height - height_buffer),
        ),
        make_rectangle(
            Point(
                parking_stall_width + lane_width + width_buffer,
                3 * parking_stall_height + height_buffer,
            ),
            Point(env_width, env_height),
        ),
    ]

    env_params = EnvironmentParams(
        env_width=env_width,
        env_height=env_height,
        desired_position=Point(
            parking_stall_width + lane_width + parking_stall_width / 2,
            2.5 * parking_stall_height,
        ),
        desired_orientation=math.radians(90),
        obstacles=obstacles,
        pos_tolerance=0.1,
        orient_tolerance=math.radians(5),
        veloc_tolerance=0.1,
        initial_position_bounds=make_rectangle(
            Point(parking_stall_width, 0),
            Point(
                env_width - parking_stall_width,
                2 * parking_stall_height - height_buffer,
            ),
        ),
        initial_orientation_bounds=(math.radians(90), math.radians(90)),
    )

    return env_params


# Pre-made Vehicles


def standard_car(mode: Literal["parking", "highway"] = "parking") -> CarParams:

    if mode == "parking":
        speed_range = (-2.25, 4.5)
        max_accel = 1.0
        lidar_range = 15.0
    elif mode == "highway":
        speed_range = (-13.0, 31.0)
        max_accel = 4.0
        lidar_range = 50.0
    else:
        raise ValueError(f"Unknown mode '{mode}' for standard_car")

    car_params = CarParams(
        length=4.57,
        width=1.83,
        front_axle_offset=1.5,
        rear_axle_offset=1.5,
        speed_range=speed_range,
        max_accel=max_accel,
        max_steering_angle=math.radians(40),
        max_steering_rate=math.radians(40),
        lidar_range=lidar_range,
        num_lidar_meas=10,
        wheel_radius=0.3,
        wheel_thickness=0.22,
    )
    return car_params


# Visualization


def visualize_scenario(car_params: CarParams, env_params: EnvironmentParams) -> None:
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
    visualize_scenario(
        standard_car("parking"), perpendicular_parking_scenario("standard")
    )
