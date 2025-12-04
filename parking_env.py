import math
from typing import cast, Callable

import gymnasium as gym
from gymnasium.core import RenderFrame
import numpy as np
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from env_utils import (
    CarParams,
    EnvironmentParams,
    sample_initial_pose,
    compute_lidar_measurements,
    compute_state_update,
)
from geom_utils import (
    transform_to_new_frame,
    compute_car_center,
    get_car_polygon,
    get_wheel_polygons,
    get_lidar_rays,
    detect_collision,
)
from plotting import plot_polygon, plot_linestring
from utils import normalize_angle

# Environment Class


class ParkingEnv(gym.Env):
    """A car parking environment for reinforcement learning."""

    def __init__(
        self,
        car_params: CarParams,
        env_params: EnvironmentParams,
        reward_function: Callable[[np.ndarray, bool, bool], float],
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
            reward_function: Callable[[np.ndarray, bool, bool], float]
                A function that computes the reward given the current observation, whether the car is within tolerance, and whether a collision has occurred.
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
        self._reward_function = reward_function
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
        reward = self._reward_function(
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
