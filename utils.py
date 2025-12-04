from shapely import Polygon, Point


def make_rectangle(bottom_left: Point, top_right: Point) -> Polygon:
    return Polygon(
        [
            (bottom_left.x, bottom_left.y),
            (top_right.x, bottom_left.y),
            (top_right.x, top_right.y),
            (bottom_left.x, top_right.y),
        ]
    )
