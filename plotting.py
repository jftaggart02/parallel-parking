from typing import Any

from shapely.geometry import Polygon, LineString
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon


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
