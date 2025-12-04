import math

import numpy as np
from env import ParkingEnv, CarParams, EnvironmentParams, plot_polygon
from shapely.geometry import Polygon, Point
import matplotlib.pyplot as plt


def test() -> None:

    obstacles = [
        Polygon([(0, 0), (2, 0), (2, 10), (0, 10)]),
        Polygon([(8, 8), (10, 8), (10, 10), (8, 10)]),
        Polygon([(8, 0), (10, 0), (10, 2), (8, 2)]),
    ]

    env_params = EnvironmentParams(
        env_width=10,
        env_height=10,
        desired_position=Point(9, 5),
        desired_orientation=np.pi / 2,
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
        accel_range=(-7, 4),
        max_steering_angle=math.radians(30),
        max_steering_rate=math.radians(30),
        lidar_range=15.0,
        num_lidar_meas=10,
    )

    env = ParkingEnv(env_params=env_params, car_params=car_params, render_mode="human")
    env.reset()
    env.render()

    input("Press Enter to continue...")


if __name__ == "__main__":
    test()
