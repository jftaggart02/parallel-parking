from dataclasses import dataclass
import math

import numpy as np
from shapely.geometry import Point, Polygon
from geom_utils import (
    get_car_polygon,
    detect_collision,
    compute_car_center,
    closest_intersection_distance,
)
from utils import normalize_angle, clamp


# Dataclasses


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
        max_accel: float
            Maximum acceleration / deceleration of the car (meters/second^2)
        max_steering_angle: float
            Maximum steering angle of the car (radians)
        max_steering_rate: float
            Maximum rate of change of the steering angle (radians/second)
        lidar_range: float
            Maximum range of the LIDAR sensor (meters)
        num_lidar_meas: int
            Number of equally-spaced LIDAR measurements per scan
        wheel_radius: float
            Radius of the car's wheels (meters)
        wheel_thickness: float
            Thickness of the car's wheels (meters)
    """

    length: float
    width: float
    front_axle_offset: float
    rear_axle_offset: float
    speed_range: tuple[float, float]
    max_accel: float
    max_steering_angle: float
    max_steering_rate: float
    lidar_range: float
    num_lidar_meas: int
    wheel_radius: float
    wheel_thickness: float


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
        pos_tolerance: float
            Position tolerance for successful parking (meters)
        orient_tolerance: float
            Orientation tolerance for successful parking (radians)
        veloc_tolerance: float
            Velocity tolerance for successful parking (meters/second)
        initial_position_bounds: Polygon | None
            If given, ensures the car begins an episode within this region.
        initial_orientation_bounds: tuple[float, float] | None
            Bounds for sampling the initial orientation of the car (radians) as [min, max].
    """

    env_width: float
    env_height: float
    desired_position: Point
    desired_orientation: float
    obstacles: list[Polygon]
    pos_tolerance: float
    orient_tolerance: float
    veloc_tolerance: float
    initial_position_bounds: Polygon | None = None
    initial_orientation_bounds: tuple[float, float] | None = None


# Utility Functions


def sample_initial_pose(
    env_boundary: Polygon,
    obstacles: list[Polygon],
    length: float,
    width: float,
    rear_axle_offset: float,
    np_random: np.random.Generator,
    initial_position_bounds: Polygon | None,
    initial_orientation_bounds: tuple[float, float] | None,
    num_tries: int = 10_000,
) -> np.ndarray:
    """Sample a valid initial pose for the car within the environment boundaries and not colliding with obstacles.

    Args
    ----
        env_boundary: Polygon
            The boundary of the environment
        obstacles: list[Polygon]
            List of obstacles in the environment
        length: float
            Length of the car
        width: float
            Width of the car
        rear_axle_offset: float
            Offset of the rear axle from the car's center
        np_random: np.random.Generator
            Numpy random number generator
        initial_position_bounds: Polygon | None
            If given, ensures the car begins an episode within this region.
        initial_orientation_bounds: tuple[float, float] | None
            Bounds for sampling the initial orientation of the car (radians) as [min, max].
        num_tries: int
            Number of attempts to sample a valid pose

    Returns
    -------
        np.ndarray
            The sampled initial state (x, y, orientation, linear velocity, steering angle)
    """
    found_valid_pose = False

    state = np.zeros(5, dtype=np.float32)

    minx, miny, maxx, maxy = (
        initial_position_bounds.bounds
        if initial_position_bounds is not None
        else env_boundary.bounds
    )
    for _ in range(num_tries):
        x = np_random.uniform(minx, maxx)
        y = np_random.uniform(miny, maxy)
        theta = (
            np_random.uniform(*initial_orientation_bounds)
            if initial_orientation_bounds is not None
            else np_random.uniform(-math.pi, math.pi)
        )
        car_polygon = get_car_polygon(
            x=x,
            y=y,
            orientation=theta,
            length=length,
            width=width,
            rear_axle_offset=rear_axle_offset,
        )

        if detect_collision(car_polygon, obstacles, env_boundary):
            continue

        if (
            initial_position_bounds is not None
            and not initial_position_bounds.contains(car_polygon)
        ):
            continue

        state[0] = x
        state[1] = y
        state[2] = theta
        found_valid_pose = True
        break

    if not found_valid_pose:
        raise RuntimeError(
            f"Failed to sample a valid initial pose for the car after {num_tries} tries."
        )

    return state


def compute_state_update(
    state: np.ndarray,
    wheel_base: float,
    action: np.ndarray,
    timestep: float,
    speed_range: tuple[float, float],
    max_steering_angle: float,
) -> np.ndarray:
    """Compute the next state of the car using a kinematic bicycle model.

    Args
    ----
        state: np.ndarray
            The current state of the car (x, y, orientation, linear velocity, steering angle)
        wheel_base: float
            The distance between the front and rear axles of the car
        action: np.ndarray
            The action to be applied (acceleration, steering angle rate)
        timestep: float
            The time duration over which to apply the action

    Returns
    -------
        np.ndarray
            The next state of the car (x, y, orientation, linear velocity, steering angle)
    """
    # Calculate state derivatives
    state_derivative = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    state_derivative[0] = state[3] * math.cos(state[2])
    state_derivative[1] = state[3] * math.sin(state[2])
    state_derivative[2] = state[3] / wheel_base * math.tan(state[4])
    state_derivative[3] = action[0]
    state_derivative[4] = action[1]

    # Update state
    next_state = state + state_derivative * timestep

    # Clamp values and wrap angles
    next_state[2] = normalize_angle(next_state[2])
    next_state[3] = clamp(next_state[3], speed_range[0], speed_range[1])
    next_state[4] = clamp(next_state[4], -max_steering_angle, max_steering_angle)

    return next_state


def compute_lidar_measurements(
    state: np.ndarray,
    num_lidar_meas: int,
    rear_axle_offset: float,
    lidar_range: float,
    obstacles: list[Polygon],
    env_boundary: Polygon,
) -> np.ndarray:
    """Compute LIDAR measurements for the given state and environment.

    Args
    ----
        state: np.ndarray
            The current state of the car (x, y, orientation, linear velocity, steering angle)
        num_lidar_meas: int
            Number of LIDAR measurements
        rear_axle_offset: float
            Offset of the rear axle from the car's center
        lidar_range: float
            Maximum range of the LIDAR
        obstacles: list[Polygon]
            List of obstacles in the environment
        env_boundary: Polygon
            The boundary of the environment

    Returns
    -------
        np.ndarray
            Array of LIDAR measurements
    """

    lidar_meas = np.full(num_lidar_meas, lidar_range, dtype=np.float32)

    angles = [
        state[2] + i * 2 * math.pi / num_lidar_meas for i in range(num_lidar_meas)
    ]
    car_center = Point(
        compute_car_center(state[0], state[1], state[2], rear_axle_offset)
    )
    for i, angle in enumerate(angles):
        ray_end = Point(
            car_center.x + lidar_range * math.cos(angle),
            car_center.y + lidar_range * math.sin(angle),
        )
        min_distance = lidar_range
        for obstacle in obstacles + [env_boundary]:
            inter_dist = closest_intersection_distance(car_center, ray_end, obstacle)
            if inter_dist is not None:
                min_distance = min(inter_dist, min_distance)
        lidar_meas[i] = min_distance

    return lidar_meas
