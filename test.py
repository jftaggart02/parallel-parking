import math

import numpy as np
from scenarios import perpendicular_parking_scenario, standard_car
from reward_functions import perpendicular_parking_reward
from parking_env import ParkingEnv


def test_reset_and_render() -> None:

    car_params = standard_car()
    env_params = perpendicular_parking_scenario()

    env = ParkingEnv(
        env_params=env_params,
        car_params=car_params,
        reward_function=perpendicular_parking_reward,
        timestep=0.1,
        render_mode="human",
        render_in_original_frame=True,
        show_lidar_rays=True,
    )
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
    car_params = standard_car("parking")
    env_params = perpendicular_parking_scenario("standard")
    env = ParkingEnv(
        env_params=env_params,
        car_params=car_params,
        reward_function=perpendicular_parking_reward,  # Doesn't matter
        timestep=0.1,
        render_mode="human",
        render_in_original_frame=True,
        show_lidar_rays=True,
        show_initial_position_bounds=True,
    )
    obs, info = env.reset()
    done = False
    env.render()

    input("Press Enter to continue...")

    current_time = 0.0
    while not done:
        print(f"Current Time: {current_time:.2f} seconds")
        if current_time < 3.0:
            action = np.array([10.0, math.radians(0.0)])
        elif current_time < 7.0:
            action = np.array([-10.0, math.radians(-10.0)])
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
