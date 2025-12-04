from dataclasses import dataclass
import math
from typing import Any, cast, TypeVar

import gymnasium as gym
from gymnasium.core import RenderFrame
import numpy as np
from shapely.geometry import Point, Polygon, LineString, MultiPoint, GeometryCollection
from shapely.affinity import translate, rotate
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv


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
    """

    env_width: float
    env_height: float
    desired_position: Point
    desired_orientation: float
    obstacles: list[Polygon]
    pos_tolerance: float
    orient_tolerance: float


# Geometric utility functions

T = TypeVar("T", Polygon, LineString)


def transform_to_new_frame(
    x: float, y: float, theta: float, geoms: list[T], inv: bool
) -> list[T]:
    """Transform a list of polygons to a new coordinate frame.

    Args
    ----
        x: float
            X coordinate of the new frame's origin wrt the old frame
        y: float
            Y coordinate of the new frame's origin wrt the old frame
        theta: float
            Rotation angle of the new frame in radians clockwise from x-axis of the old frame
        geoms: list[T]
            Sequence of Shapely geometries to be transformed
        inv: bool
            If True, perform the inverse transformation (from new frame to old frame). If False, perform the forward transformation (from old frame to new frame).

    Returns
    -------
        list[T]
            List of transformed Shapely Polygons
    """
    if inv:
        transformed_geoms = [
            translate(
                rotate(
                    geom,
                    theta,
                    origin=(0, 0),
                    use_radians=True,
                ),
                xoff=x,
                yoff=y,
            )
            for geom in geoms
        ]
        return transformed_geoms
    transformed_geoms = [
        rotate(
            translate(
                geom,
                xoff=-x,
                yoff=-y,
            ),
            -theta,
            origin=(0, 0),
            use_radians=True,
        )
        for geom in geoms
    ]
    return transformed_geoms


def get_car_polygon(
    x: float,
    y: float,
    orientation: float,
    length: float,
    width: float,
    rear_axle_offset: float,
) -> Polygon:
    """Get the Shapely Polygon representing the car's current position and orientation.

    Args
    ----
        x: float
            X position of the rear axle of the car
        y: float
            Y position of the rear axle of the car
        orientation: float
            Orientation of the car in radians wrt the positive x-axis
        car_params: CarParams
            Physical parameters of the car

    Returns
    -------
        Polygon
            Shapely Polygon of the car
    """

    # Calculate the center of the car based on the rear axle position and orientation
    car_center_x, car_center_y = compute_car_center(
        rear_axle_x=x,
        rear_axle_y=y,
        orientation=orientation,
        rear_axle_offset=rear_axle_offset,
    )

    # Define the corners of the car relative to its center
    half_length = length / 2
    half_width = width / 2
    car_poly = Polygon(
        [
            Point(-half_length, -half_width),
            Point(half_length, -half_width),
            Point(half_length, half_width),
            Point(-half_length, half_width),
        ]
    )

    # Rotate and translate the car to its current position and orientation
    car_poly = rotate(
        car_poly,
        orientation,
        origin=Point(0, 0),
        use_radians=True,
    )
    car_poly = translate(
        car_poly,
        xoff=car_center_x,
        yoff=car_center_y,
    )

    return car_poly


def get_wheel_polygons(
    x: float,
    y: float,
    orientation: float,
    steering_angle: float,
    width: float,
    front_axle_offset: float,
    rear_axle_offset: float,
    wheel_radius: float,
    wheel_thickness: float,
) -> list[Polygon]:
    """Get the Shapely Polygons representing the car's wheels' current positions and orientations.

    Args
    ----
        x: float
            X position of the rear axle of the car
        y: float
            Y position of the rear axle of the car
        orientation: float
            Orientation of the car in radians wrt the positive x-axis
        steering_angle: float
            Steering angle of the front wheels in radians
        width: float
            Width of the car (meters)
        front_axle_offset: float
            Distance from the center of the car to the front axle (meters)
        rear_axle_offset: float
            Distance from the center of the car to the rear axle (meters)
        wheel_radius: float
            Radius of the car's wheels (meters)
        wheel_thickness: float
            Thickness of the car's wheels (meters)

    Returns
    -------
        wheels: list[Polygon]
            List of Shapely Polygons for the car's wheels in the order:
            [back_left, back_right, front_left, front_right]
    """

    # Calculate the center of the car based on the rear axle position and orientation
    car_center_x, car_center_y = compute_car_center(
        rear_axle_x=x,
        rear_axle_y=y,
        orientation=orientation,
        rear_axle_offset=rear_axle_offset,
    )

    half_wheel_thickness = wheel_thickness / 2
    half_car_width = width / 2

    # Create wheel polygons centered at the origin
    wheel_poly = Polygon(
        [
            Point(-wheel_radius, -half_wheel_thickness),
            Point(wheel_radius, -half_wheel_thickness),
            Point(wheel_radius, half_wheel_thickness),
            Point(-wheel_radius, half_wheel_thickness),
        ]
    )

    # Translate back wheels to their respective axle positions
    back_left_wheel = translate(
        wheel_poly,
        xoff=-rear_axle_offset,
        yoff=half_car_width,
    )
    back_right_wheel = translate(
        wheel_poly,
        xoff=-rear_axle_offset,
        yoff=-half_car_width,
    )

    # Rotate front wheels by the steering angle first and then translate
    front_left_wheel = rotate(
        wheel_poly,
        steering_angle,
        origin=Point(0, 0),
        use_radians=True,
    )
    front_left_wheel = translate(
        front_left_wheel,
        xoff=front_axle_offset,
        yoff=half_car_width,
    )
    front_right_wheel = rotate(
        wheel_poly,
        steering_angle,
        origin=Point(0, 0),
        use_radians=True,
    )
    front_right_wheel = translate(
        front_right_wheel,
        xoff=front_axle_offset,
        yoff=-half_car_width,
    )

    # Rotate and translate all wheels to the car's current position and orientation
    wheels = [back_left_wheel, back_right_wheel, front_left_wheel, front_right_wheel]
    rotated_translated_wheels = []
    for wheel in wheels:
        rotated_translated_wheel = rotate(
            wheel,
            orientation,
            origin=Point(0, 0),
            use_radians=True,
        )
        rotated_translated_wheel = translate(
            rotated_translated_wheel,
            xoff=car_center_x,
            yoff=car_center_y,
        )
        rotated_translated_wheels.append(rotated_translated_wheel)

    assert len(rotated_translated_wheels) == 4

    return rotated_translated_wheels


def get_lidar_rays(
    x: float,
    y: float,
    orientation: float,
    rear_axle_offset: float,
    lidar_meas: np.ndarray,
) -> list[LineString]:
    """Get lines representing the LIDAR rays based on the car's position and orientation.

    Args
    ----
        x: float
            X position of the rear axle of the car
        y: float
            Y position of the rear axle of the car
        orientation: float
            Orientation of the car in radians wrt the positive x-axis
        rear_axle_offset: float
            Offset of the rear axle from the car's center
        lidar_meas: np.ndarray
            Array of LIDAR measurements
    """

    rays = []
    car_center = Point(compute_car_center(x, y, orientation, rear_axle_offset))
    num_meas = lidar_meas.shape[0]
    for i in range(num_meas):
        angle = orientation + i * 2 * math.pi / num_meas
        ray_end = Point(
            car_center.x + lidar_meas[i] * math.cos(angle),
            car_center.y + lidar_meas[i] * math.sin(angle),
        )
        ray = LineString([car_center, ray_end])
        rays.append(ray)
    return rays


def compute_car_center(
    rear_axle_x: float,
    rear_axle_y: float,
    orientation: float,
    rear_axle_offset: float,
) -> tuple[float, float]:
    """Compute the position of the car's center based on the rear axle position and orientation.

    Args
    ----
        rear_axle_x: float
            X position of the rear axle
        rear_axle_y: float
            Y position of the rear axle
        orientation: float
            Orientation of the car in radians wrt the positive x-axis
        rear_axle_offset: float
            Offset of the rear axle from the car's center

    Returns
    -------
        center_x: float
            X position of the car's center
        center_y: float
            Y position of the car's center
    """

    center_x = rear_axle_x + rear_axle_offset * math.cos(orientation)
    center_y = rear_axle_y + rear_axle_offset * math.sin(orientation)
    return (center_x, center_y)


def detect_collision(
    car_polygon: Polygon, obstacles: list[Polygon], env_boundary: Polygon
) -> bool:
    """Detect if the car is colliding with any obstacles or outside the environment boundary.

    Args
    ----
        car_polygon: Polygon
            The polygon representing the car's position and orientation
        obstacles: list[Polygon]
            List of obstacles in the environment
        env_boundary: Polygon
            The boundary of the environment

    Returns
    -------
        bool
            True if a collision is detected, False otherwise
    """

    # Check if the car is strictly inside the environment boundary
    if not car_polygon.within(env_boundary):
        return True

    # Check for intersection with any obstacles
    for obstacle in obstacles:
        if car_polygon.intersects(obstacle):
            return True

    return False


def closest_intersection_distance(
    origin: Point, end: Point, polygon: Polygon
) -> float | None:
    """Compute the distance to the closest intersection point between a ray and a polygon.

    Args
    ----
        origin: Point
            Origin point of the ray
        end: Point
            End point of the ray
        polygon: Polygon
            A Shapely Polygon to check for intersection

    Returns
    -------
        intersection: float | None
            The distance to the closest intersection point if any, otherwise None
    """
    ray = LineString([origin, end])
    inter = ray.intersection(polygon.boundary)

    # If there is no intersection, return None
    if inter.is_empty:
        return None

    # Convert intersection geometry to list of points
    if isinstance(inter, Point):
        points = [inter]
    elif isinstance(inter, MultiPoint):
        points = list(inter.geoms)
    elif isinstance(inter, GeometryCollection):
        points = [geom for geom in inter.geoms if isinstance(geom, Point)]
        if not points:
            return None
    elif isinstance(inter, LineString):
        points = [Point(coord) for coord in inter.coords]
    else:
        raise TypeError(f"Unexpected intersection geometry type: {type(inter)}")

    # Compute distances from the ray origin
    dists = [
        np.linalg.norm(np.array(p.coords[0]) - np.array(origin.coords[0]))
        for p in points
    ]

    # Return the closest intersection point
    return float(np.min(dists))


# Environment specific utility functions


def sample_initial_pose(
    env_boundary: Polygon,
    obstacles: list[Polygon],
    length: float,
    width: float,
    rear_axle_offset: float,
    np_random: np.random.Generator,
    num_tries: int = 1000,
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

    Returns
    -------
        np.ndarray
            The sampled initial state (x, y, orientation, linear velocity, steering angle)
    """
    found_valid_pose = False

    state = np.zeros(5, dtype=np.float32)

    minx, miny, maxx, maxy = env_boundary.bounds
    for _ in range(num_tries):
        x = np_random.uniform(minx, maxx)
        y = np_random.uniform(miny, maxy)
        theta = np_random.uniform(-math.pi, math.pi)
        car_polygon = get_car_polygon(
            x=x,
            y=y,
            orientation=theta,
            length=length,
            width=width,
            rear_axle_offset=rear_axle_offset,
        )
        if not detect_collision(car_polygon, obstacles, env_boundary):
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


def calculate_reward(obs: np.ndarray, within_tolerance: bool, collision: bool) -> float:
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


# General Utility Functions


def clamp(x: float, lo: float, hi: float) -> float:
    """Clamp x to the inclusive range [lo, hi]."""
    return max(lo, min(x, hi))


def normalize_angle(theta: float) -> float:
    """Normalize angle to the range [-pi, pi].

    Args
    ----
        theta: float
            Angle in radians

    Returns
    -------
        float
            Normalized angle in radians within [-pi, pi]
    """
    return math.atan2(math.sin(theta), math.cos(theta))


# Plotting Utility Functions


def plot_polygon(ax: plt.Axes, poly: Polygon, **kwargs: Any) -> None:
    """Plot a Shapely Polygon on a Matplotlib Axes.

    Args
    ----
        ax: plt.Axes
            Matplotlib Axes to plot on
        poly: Polygon
            Shapely Polygon to plot
        **kwargs: Any
            Additional keyword arguments passed to Matplotlib Polygon patch
    """

    if poly.is_empty:
        return

    patch = MplPolygon(list(poly.exterior.coords), closed=True, **kwargs)
    ax.add_patch(patch)


def plot_linestring(ax: plt.Axes, line: LineString, **kwargs: Any) -> None:
    """Plot a Shapely LineString on a Matplotlib Axes.

    Args
    ----
        ax: plt.Axes
            Matplotlib Axes to plot on
        line: LineString
            Shapely LineString to plot
        **kwargs: Any
            Additional keyword arguments passed to Matplotlib plot
    """

    if line.is_empty:
        return

    x, y = line.xy
    ax.plot(x, y, **kwargs)


# Environment Class


class ParkingEnv(gym.Env):
    """A car parking environment for reinforcement learning."""

    def __init__(
        self,
        car_params: CarParams,
        env_params: EnvironmentParams,
        timestep: float,
        render_mode: str | None = None,
        render_in_original_frame: bool = True,
        show_lidar_rays: bool = False,
    ):
        """Initialize the parallel parking environment.

        Args
        ----
            car_params: CarParams
                Physical and dynamic parameters of the car
            env_params: EnvironmentParams
                Parameters defining the environment
            timestep: float
                Time duration of each simulation step (seconds)
            render_mode: str | None
                The render mode to use. Supported modes are: None, "human", "rgb_array
            render_in_original_frame: bool
                If True, render the environment in the original coordinate frame. If False, render in the transformed frame where the desired parking spot is at the origin and aligned with the x-axis.
            show_lidar_rays: bool
                If True, render the LIDAR rays in the visualization.
        """

        super().__init__()

        # Store parameters
        self._car_params = car_params
        self._pos_tolerance = env_params.pos_tolerance
        self._orient_tolerance = env_params.orient_tolerance
        self._desired_position = env_params.desired_position
        self._desired_orientation = env_params.desired_orientation
        self._timestep = timestep
        self.render_mode = render_mode
        self._render_in_original_frame = render_in_original_frame
        self._show_lidar_rays = show_lidar_rays

        # Create the environment boundary polygon
        env_boundary = Polygon(
            [
                (0, 0),
                (env_params.env_width, 0),
                (env_params.env_width, env_params.env_height),
                (0, env_params.env_height),
            ]
        )

        # Transform the coordinate frame such that the origin is centered at the desired position and the x-axis is aligned with the desired orientation
        self._obstacles = transform_to_new_frame(
            x=env_params.desired_position.x,
            y=env_params.desired_position.y,
            theta=env_params.desired_orientation,
            geoms=env_params.obstacles,
            inv=False,
        )
        self._env_boundary = transform_to_new_frame(
            x=env_params.desired_position.x,
            y=env_params.desired_position.y,
            theta=env_params.desired_orientation,
            geoms=[env_boundary],
            inv=False,
        )[0]

        # Initialize internal state
        self._state = np.zeros(5, dtype=np.float32)
        self._lidar_meas = np.full(
            car_params.num_lidar_meas, car_params.lidar_range, dtype=np.float32
        )

        # Initialize observation and action spaces
        self.observation_space = gym.spaces.Box(
            shape=(5 + car_params.num_lidar_meas,),
            low=-np.inf,
            high=np.inf,
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            shape=(2,),
            low=np.array([-car_params.max_accel, -car_params.max_steering_rate]),
            high=np.array([car_params.max_accel, car_params.max_steering_rate]),
            dtype=np.float32,
        )

        # Matplotlib caching for render
        self._fig: plt.Figure | None = None
        self._ax: plt.Axes | None = None
        self._canvas: FigureCanvas | None = None

    def _get_obs(self) -> np.ndarray:
        """Get the current observation of the environment.

        Returns
        -------
            np.ndarray
                Current observation of the environment
        """

        # Combine state and LIDAR measurements into a single observation array
        obs = np.concatenate((self._state, self._lidar_meas)).astype(np.float32)

        # Transform the observation position from rear axle to center of car
        car_center = compute_car_center(
            self._state[0],
            self._state[1],
            self._state[2],
            self._car_params.rear_axle_offset,
        )
        obs[0] = car_center[0]
        obs[1] = car_center[1]

        return obs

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

        if self.np_random is None:
            raise RuntimeError("Random number generator not initialized")

        # Start by setting state to zeros and lidar measurements to max range
        self._state = np.zeros(5, dtype=np.float32)
        self._lidar_meas = np.full(
            self._car_params.num_lidar_meas,
            self._car_params.lidar_range,
            dtype=np.float32,
        )

        # Sample a valid initial pose for the car within the environment boundaries and not colliding with obstacles
        self._state = sample_initial_pose(
            env_boundary=self._env_boundary,
            obstacles=self._obstacles,
            length=self._car_params.length,
            width=self._car_params.width,
            rear_axle_offset=self._car_params.rear_axle_offset,
            np_random=self.np_random,
        )

        # Compute the LIDAR measurements for the initial state
        self._lidar_meas = compute_lidar_measurements(
            state=self._state,
            num_lidar_meas=self._car_params.num_lidar_meas,
            rear_axle_offset=self._car_params.rear_axle_offset,
            lidar_range=self._car_params.lidar_range,
            obstacles=self._obstacles,
            env_boundary=self._env_boundary,
        )

        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Take a step in the environment using the given action.

        Args
        ----
            action: np.ndarray
                Action to take in the environment

        Returns
        -------
            obs: np.ndarray
                Observation after taking the action
            reward: float
                Reward received after taking the action
            terminated: bool
                Whether the episode has terminated
            truncated: bool
                Whether the episode has been truncated
            info: dict
                Additional information about the environment
        """

        # First, update the state using a simple kinematic bicycle model
        self._state = compute_state_update(
            state=self._state,
            wheel_base=(
                self._car_params.length
                - self._car_params.front_axle_offset
                - self._car_params.rear_axle_offset
            ),
            action=action,
            timestep=self._timestep,
            speed_range=self._car_params.speed_range,
            max_steering_angle=self._car_params.max_steering_angle,
        )

        # Next, update the LIDAR measurements
        self._lidar_meas = compute_lidar_measurements(
            state=self._state,
            num_lidar_meas=self._car_params.num_lidar_meas,
            rear_axle_offset=self._car_params.rear_axle_offset,
            lidar_range=self._car_params.lidar_range,
            obstacles=self._obstacles,
            env_boundary=self._env_boundary,
        )

        # Next, calculate whether a collision has occurred
        car_polygon = get_car_polygon(
            x=self._state[0],
            y=self._state[1],
            orientation=self._state[2],
            length=self._car_params.length,
            width=self._car_params.width,
            rear_axle_offset=self._car_params.rear_axle_offset,
        )
        collision = detect_collision(car_polygon, self._obstacles, self._env_boundary)

        # Next, check if the car is within the position and orientation tolerances
        obs = self._get_obs()
        within_tolerance = (
            math.hypot(obs[0], obs[1]) <= self._pos_tolerance
            and abs(normalize_angle(obs[2])) <= self._orient_tolerance
        )

        # Calculate the reward
        reward = calculate_reward(
            obs,
            within_tolerance,
            collision,
        )

        # Determine if the episode has terminated
        terminated = within_tolerance or collision
        truncated = False

        return obs, reward, terminated, truncated, self._get_info()

    def render(self) -> RenderFrame | list[RenderFrame] | None:
        """Render the environment."""

        if self.render_mode is None:
            raise RuntimeError("Render mode not set for environment.")

        # lazy-create figure/axes and Agg canvas
        if self._fig is None or self._ax is None:
            self._fig, self._ax = plt.subplots(figsize=(6, 6))
            self._canvas = FigureCanvas(self._fig)

        ax = self._ax
        ax.clear()

        # Get car and wheel polygons
        car_polygon = get_car_polygon(
            x=self._state[0],
            y=self._state[1],
            orientation=self._state[2],
            length=self._car_params.length,
            width=self._car_params.width,
            rear_axle_offset=self._car_params.rear_axle_offset,
        )
        wheels = get_wheel_polygons(
            x=self._state[0],
            y=self._state[1],
            orientation=self._state[2],
            steering_angle=self._state[4],
            width=self._car_params.width,
            front_axle_offset=self._car_params.front_axle_offset,
            rear_axle_offset=self._car_params.rear_axle_offset,
            wheel_radius=self._car_params.wheel_radius,
            wheel_thickness=self._car_params.wheel_thickness,
        )

        # Get LIDAR rays
        if self._show_lidar_rays:
            lidar_rays = get_lidar_rays(
                x=self._state[0],
                y=self._state[1],
                orientation=self._state[2],
                rear_axle_offset=self._car_params.rear_axle_offset,
                lidar_meas=self._lidar_meas,
            )
        else:
            lidar_rays = []

        # Get desired parking spot polygon for visualization
        desired_parking_spot = get_car_polygon(
            x=0.0,
            y=0.0,
            orientation=0.0,
            length=self._car_params.length,
            width=self._car_params.width,
            rear_axle_offset=0.0,
        )

        # Rotate and translate the environment back to the original coordinate frame for rendering
        if self._render_in_original_frame:
            inv_obstacles = transform_to_new_frame(
                x=self._desired_position.x,
                y=self._desired_position.y,
                theta=self._desired_orientation,
                geoms=self._obstacles,
                inv=True,
            )
            inv_env_boundary = transform_to_new_frame(
                x=self._desired_position.x,
                y=self._desired_position.y,
                theta=self._desired_orientation,
                geoms=[self._env_boundary],
                inv=True,
            )[0]
            inv_car_polygon = transform_to_new_frame(
                x=self._desired_position.x,
                y=self._desired_position.y,
                theta=self._desired_orientation,
                geoms=[car_polygon],
                inv=True,
            )[0]
            bl, br, fl, fr = transform_to_new_frame(
                x=self._desired_position.x,
                y=self._desired_position.y,
                theta=self._desired_orientation,
                geoms=wheels,
                inv=True,
            )
            inv_rays = transform_to_new_frame(
                x=self._desired_position.x,
                y=self._desired_position.y,
                theta=self._desired_orientation,
                geoms=lidar_rays,
                inv=True,
            )
            inv_parking_spot = transform_to_new_frame(
                x=self._desired_position.x,
                y=self._desired_position.y,
                theta=self._desired_orientation,
                geoms=[desired_parking_spot],
                inv=True,
            )[0]
        else:
            inv_obstacles = self._obstacles
            inv_env_boundary = self._env_boundary
            inv_car_polygon = car_polygon
            bl, br, fl, fr = wheels
            inv_rays = lidar_rays
            inv_parking_spot = desired_parking_spot

        # Draw environment and obstacles
        plot_polygon(ax, inv_env_boundary, facecolor="none", edgecolor="black")
        for obs in inv_obstacles:
            plot_polygon(ax, obs, facecolor="lightgray", edgecolor="gray")

        plot_polygon(
            ax, inv_car_polygon, facecolor="red", edgecolor="darkred", alpha=0.6
        )

        plot_polygon(ax, bl, facecolor="black", edgecolor="dimgray")
        plot_polygon(ax, br, facecolor="black", edgecolor="dimgray")
        plot_polygon(ax, fl, facecolor="blue", edgecolor="lightblue")
        plot_polygon(ax, fr, facecolor="blue", edgecolor="lightblue")

        for ray in inv_rays:
            plot_linestring(ax, ray, color="green", linewidth=1.0, alpha=0.5)

        plot_polygon(
            ax,
            inv_parking_spot,
            facecolor="none",
            edgecolor="green",
            linestyle="--",
            linewidth=2.0,
        )

        ax.set_aspect("equal", "box")
        ax.relim()
        ax.autoscale_view()

        if self.render_mode == "human":
            # show non-blocking interactive window (use plt.pause to let the GUI update)
            self._fig.canvas.draw()
            plt.show(block=False)
            plt.pause(0.001)
            return None
        elif self.render_mode == "rgb_array":
            # draw to Agg and return uint8 HxWx3 image
            assert self._canvas is not None
            self._canvas.draw()
            # print_to_buffer() returns (buffer, (width, height)) as ARGB bytes
            buf, (w, h) = self._canvas.print_to_buffer()
            arr = np.frombuffer(buf, dtype=np.uint8)
            arr = arr.reshape((h, w, 4))  # ARGB
            # convert ARGB -> RGB and return a contiguous array
            rgb = arr[:, :, 1:4].copy()
            return cast(RenderFrame, rgb)
        else:
            raise ValueError(f"Unsupported render_mode: {self.render_mode}")


def make_vec_parking_env(
    num_envs: int = 8, max_episode_steps: int | None = None, **kwargs: Any
) -> SubprocVecEnv:
    """Make a vectorized parking environment with multiple parallel instances.

    Args
    ----
        num_envs: int
            Number of parallel environment instances
        max_episode_steps: int | None
            Maximum number of steps per episode. If None, no limit is applied.
        **kwargs: Any
            Additional keyword arguments passed to the ParkingEnv constructor
    """

    def make_env() -> gym.Env:
        if max_episode_steps is not None:
            return Monitor(
                TimeLimit(ParkingEnv(**kwargs), max_episode_steps=max_episode_steps)
            )
        else:
            return Monitor(ParkingEnv(**kwargs))

    return SubprocVecEnv([make_env for _ in range(num_envs)])
