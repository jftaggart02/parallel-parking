import math
from typing import TypeVar

import numpy as np
from shapely.geometry import Point, Polygon, LineString, MultiPoint, GeometryCollection
from shapely.affinity import translate, rotate


def make_rectangle(bottom_left: Point, top_right: Point) -> Polygon:
    return Polygon(
        [
            (bottom_left.x, bottom_left.y),
            (top_right.x, bottom_left.y),
            (top_right.x, top_right.y),
            (bottom_left.x, top_right.y),
        ]
    )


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
