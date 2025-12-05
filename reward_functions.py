import math

import numpy as np
from utils import normalize_angle


def perpendicular_parking_reward(
    obs: np.ndarray, action: np.ndarray, goal_reached: bool, collision: bool
) -> float:
    """Calculate the reward.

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

    dist_to_goal = math.hypot(obs[0], obs[1])
    reward -= 0.01 * dist_to_goal

    # Penalize for each timestep taken
    reward -= 0.1

    if goal_reached:
        reward += 100.0
        print("Goal reached!")

    if collision:
        reward -= 100.0
        print("Collision occurred!")

    return reward


def go_to_goal_reward(
    obs: np.ndarray, action: np.ndarray, goal_reached: bool, collision: bool
) -> float:
    """Calculate the reward.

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

    dist_to_goal = math.hypot(obs[0], obs[1])
    reward -= 0.01 * dist_to_goal

    # Penalize for each timestep taken
    reward -= 0.1

    if goal_reached:
        reward += 100.0
        print("Goal reached!")

    if collision:
        reward -= 100.0
        print("Collision occurred!")

    return reward
