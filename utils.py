import math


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
