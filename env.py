from dataclasses import dataclass
import math

import gymnasium as gym
import numpy as np
from shapely.geometry import Point, Polygon


@dataclass
class CarParams:
    """Parameters defining the physical and dynamic properties of the car.

    Attributes
    ----------
        length: float
            Length of the car (meters)
        width: float
            Width of the car (meters)
        front_axle_offset: float
            Distance from the center of the car to the front axle (meters)
        rear_axle_offset: float
            Distance from the center of the car to the rear axle (meters)
        speed_range: tuple[float, float]
            Minimum and maximum speed of the car (meters/second)
        accel_range: tuple[float, float]
            Minimum and maximum acceleration of the car (meters/second^2)
        max_steering_angle: float
            Maximum steering angle of the car (radians)
        max_steering_rate: float
            Maximum rate of change of the steering angle (radians/second)
        lidar_range: float
            Maximum range of the LIDAR sensor (meters)
        num_lidar_meas: int
            Number of equally-spaced LIDAR measurements per scan
    """

    length: float
    width: float
    front_axle_offset: float
    rear_axle_offset: float
    speed_range: tuple[float, float]
    accel_range: tuple[float, float]
    max_steering_angle: float
    max_steering_rate: float
    lidar_range: float
    num_lidar_meas: int


@dataclass
class EnvironmentParams:
    """Parameters defining the environment.

    Attributes
    ----------
        env_width: float
            Width of the environment along the x-axis in meters
        env_height: float
            Height of the environment along the y-axis in meters
        desired_position: Point
            Center point of the parking spot (meters) defined wrt the bottom left corner of the environment.
        desired_orientation: float
            Orientation of the parking spot (radians) defined wrt the positive x-axis.
        obstacles: list[Polygon]
            List of obstacles in the environment (meters). Positions are defined wrt the bottom left corner of the environment.
        timestep: float
            Time duration of each simulation step (seconds)
        pos_tolerance: float
            Position tolerance for successful parking (meters)
        orient_tolerance: float
            Orientation tolerance for successful parking (radians)
    """

    env_width: float
    env_height: float
    desired_position: Point
    desired_orientation: float
    obstacles: list[Polygon]
    timestep: float
    pos_tolerance: float
    orient_tolerance: float


class ParkingEnv(gym.Env):
    """A car parking environment for reinforcement learning."""

    def __init__(
        self,
        car_params: CarParams,
        env_params: EnvironmentParams,
    ):
        """Initialize the parallel parking environment.

        Args
        ----
            car_params: CarParams
                Physical and dynamic parameters of the car
            env_params: EnvironmentParams
                Parameters defining the environment
        """

        super().__init__()

        self._car_params = car_params
        self._env_params = env_params

        # Internal state
        self._state = np.zeros(5, dtype=np.float32)
        self._lidar_meas = np.full(
            car_params.num_lidar_meas, car_params.lidar_range, dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            shape=(5 + car_params.num_lidar_meas,),
            low=-np.inf,
            high=np.inf,
            dtype=np.float32,
        )

        self.action_space = gym.spaces.Box(
            shape=(2,),
            low=np.array(
                [car_params.accel_range[0], car_params.max_steering_rate * -1]
            ),
            high=np.array([car_params.accel_range[1], car_params.max_steering_rate]),
            dtype=np.float32,
        )

    def _get_obs(self) -> np.ndarray:
        """Get the current observation of the environment.

        Returns
        -------
            np.ndarray
                Current observation of the environment
        """
        raise NotImplementedError

    def _get_info(self) -> dict:
        """Get additional information about the environment.

        Returns
        -------
            dict
                Additional information about the environment
        """
        return {}

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment to an initial state.

        Args
        ----
            seed: int | None
                Seed for random number generation
            options: dict | None
                Additional options for resetting the environment

        Returns
        -------
            tuple[np.ndarray, dict]
                Initial observation and additional information
        """
        super().reset(seed=seed)

        raise NotImplementedError
