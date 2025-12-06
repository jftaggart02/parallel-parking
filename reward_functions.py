import math

import numpy as np
from utils import normalize_angle


def perpendicular_parking_reward(
    obs: np.ndarray, action: np.ndarray, goal_reached: bool, collision: bool
) -> float:
    """Calculate the reward for the perpendicular parking scenario.

    Args
    ----
        obs: np.ndarray
            The current observation of the environment
        action: np.ndarray
            The action taken by the agent
        goal_reached: bool
            Whether the car has reached the goal
        collision: bool
            Whether a collision has occurred

    Returns
    -------
        reward: float
            The calculated reward
    """

    reward = 0.0

    if collision:
        reward -= 100.0
        print("Collision occurred!")
    elif goal_reached:
        reward += 100.0

        # Penalize for difference from desired orientation
        reward -= abs(normalize_angle(obs[2])) * 50.0

        # Penalize for speed
        speed_mag = abs(obs[3])
        if speed_mag > 0.1:
            reward -= (speed_mag) * 10.0

        print("Goal reached!")

    return reward


def go_to_goal_reward(
    obs: np.ndarray, action: np.ndarray, goal_reached: bool, collision: bool
) -> float:
    """Calculate the reward for the go to goal scenario.

    Args
    ----
        obs: np.ndarray
            The current observation of the environment
        action: np.ndarray
            The action taken by the agent
        goal_reached: bool
            Whether the car has reached the goal
        collision: bool
            Whether a collision has occurred

    Returns
    -------
        reward: float
            The calculated reward
    """

    reward = 0.0

    # Penalize based on distance to goal
    dist_to_goal = math.hypot(obs[0], obs[1])
    reward -= 0.01 * dist_to_goal

    # Penalize for each timestep taken to encourage getting to goal faster
    reward -= 0.1

    if goal_reached:
        reward += 100.0
        print("Goal reached!")

    if collision:
        reward -= 100.0
        print("Collision occurred!")

    return reward
