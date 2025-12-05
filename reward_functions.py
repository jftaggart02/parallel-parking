import math

import numpy as np
from utils import normalize_angle


def standard_parking_reward(
    obs: np.ndarray, within_tolerance: bool, collision: bool
) -> float:
    """Calculate the reward based on the current observation.

    Args
    ----
        obs: np.ndarray
            The current observation of the environment
        within_tolerance: bool
            Whether the car is within the position and orientation tolerances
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
    if within_tolerance:
        reward += 100.0  # success bonus

    # penalty for collisions
    if collision:
        reward += -100.0  # collision penalty

    return reward


def go_to_goal_reward(
    obs: np.ndarray, within_tolerance: bool, collision: bool
) -> float:
    """Calculate the reward based on the current observation.

    Args
    ----
        obs: np.ndarray
            The current observation of the environment
        within_tolerance: bool
            Whether the car is within the position and orientation tolerances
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

    if within_tolerance:
        reward += 100.0  # success bonus
        print("Goal reached!")

    # penalty for collisions
    if collision:
        reward -= 100.0  # collision penalty
        print("Collision occurred!")

    return reward
