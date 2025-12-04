import math

import numpy as np
from env import ParkingEnv, CarParams, EnvironmentParams
from shapely.geometry import Polygon, Point


def make_rectangle(bottom_left: Point, top_right: Point) -> Polygon:
    return Polygon(
        [
            (bottom_left.x, bottom_left.y),
            (top_right.x, bottom_left.y),
            (top_right.x, top_right.y),
            (bottom_left.x, top_right.y),
        ]
    )


def configure_test_env() -> ParkingEnv:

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
        speed_range=(-5, 30),
        max_accel=3.0,
        max_steering_angle=math.radians(45),
        max_steering_rate=math.radians(45),
        lidar_range=15.0,
        num_lidar_meas=10,
        wheel_radius=0.3,
        wheel_thickness=0.2,
    )

    env = ParkingEnv(
        env_params=env_params,
        car_params=car_params,
        render_mode="human",
        render_in_original_frame=True,
        show_lidar_rays=True,
    )
    return env


def test_reset_and_render() -> None:

    env = configure_test_env()
    obs, _ = env.reset()
    env.render()

    print(
        f"Initial Position: ({obs.item(0)}, {obs.item(1)}). Orientation: {math.degrees(obs.item(2))} degrees"
    )

    # Print lidar measurements
    lidar_measurements = obs[5 : 5 + env._car_params.num_lidar_meas]
    print("LIDAR Measurements:")
    for distance in lidar_measurements:
        print(f"Distance: {distance:.2f} meters")

    input("Press Enter to continue...")


def test_driving() -> None:
    env = configure_test_env()
    obs, info = env.reset()
    done = False
    env.render()

    input("Press Enter to continue...")

    current_time = 0.0
    while not done:
        print(f"Current Time: {current_time:.2f} seconds")
        if current_time < 3.0:
            action = np.array([0.5, math.radians(10.0)])
        elif current_time < 7.0:
            action = np.array([-1.0, math.radians(-10.0)])
        elif current_time > 10.0:
            break
        else:
            action = np.array([0.0, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        env.render()
        current_time += env._timestep
    input("Press Enter to exit...")


if __name__ == "__main__":
    # test_reset_and_render()
    test_driving()
