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

    # penalize proportional to distance from origin
    distance = math.hypot(obs[0], obs[1])
    reward += -distance

    # penalize proportional to difference between heading and x axis
    orient_diff = abs(normalize_angle(obs[2]))
    reward += -orient_diff

    # Penalize for each timestep taken
    reward += -1.0

    # Bonus for being within tolerances
    if goal_reached:
        reward += 100.0  # success bonus

    # penalty for collisions
    if collision:
        reward += -100.0  # collision penalty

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

    # reward proportional to distance from origin
    distance = math.hypot(obs[0], obs[1])
    reward -= 0.01 * distance

    # Penalize for each timestep taken
    reward -= 0.1

    if goal_reached:
        reward += 100.0  # success bonus
        print("Goal reached!")

    # penalty for collisions
    if collision:
        reward -= 100.0  # collision penalty
        print("Collision occurred!")

    return reward
