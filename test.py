import math

import numpy as np
from env import ParkingEnv, CarParams, EnvironmentParams, plot_polygon
from shapely.geometry import Polygon, Point
import matplotlib.pyplot as plt


def configure_test_env() -> ParkingEnv:
    obstacles = [
        Polygon([(0, 0), (20, 0), (20, 100), (0, 100)]),
        Polygon([(80, 80), (100, 80), (100, 100), (80, 100)]),
        Polygon([(80, 0), (100, 0), (100, 20), (80, 20)]),
    ]

    env_params = EnvironmentParams(
        env_width=100,
        env_height=100,
        desired_position=Point(90, 50),
        desired_orientation=np.pi / 2,
        obstacles=obstacles,
        timestep=0.01,
        pos_tolerance=0.1,
        orient_tolerance=math.radians(5),
    )

    car_params = CarParams(
        length=4.5,
        width=1.7,
        front_axle_offset=1.75,
        rear_axle_offset=1.75,
        speed_range=(-5, 30),
        accel_range=(-7, 4),
        max_steering_angle=math.radians(30),
        max_steering_rate=math.radians(30),
        lidar_range=15.0,
        num_lidar_meas=10,
    )

    env = ParkingEnv(env_params=env_params, car_params=car_params, render_mode="human")
    return env


def test_reset_and_render() -> None:

    env = configure_test_env()
    env.reset()
    env.render()

    input("Press Enter to continue...")


def test_driving() -> None:
    env = configure_test_env()
    obs, info = env.reset()
    done = False
    env.render()

    input("Press Enter to continue...")

    steps = 0
    while not done:
        if steps < 100:
            action = np.array([1.0, 0.0])  # Accelerate forward
        else:
            action = np.array([0.0, 0.0])  # No action
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        env.render()
        steps += 1

    input("Press Enter to exit...")


if __name__ == "__main__":
    # test_reset_and_render()
    test_driving()
