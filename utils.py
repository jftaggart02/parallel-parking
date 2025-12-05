import math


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
