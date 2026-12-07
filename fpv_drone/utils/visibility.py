"""
Check camera-to-feature segments against opaque scene shapes

Contact only at an endpoint is allowed
"""

from dataclasses import dataclass

import numpy as np
from pydrake.math import RigidTransform


def _axis_interval(start, direction, lower, upper):
    """Return the line-parameter range within one coordinate's bounds"""
    if abs(direction) < 1e-12:
        return (-np.inf, np.inf) if lower <= start <= upper else None
    crossings = ((lower - start) / direction, (upper - start) / direction)
    return min(crossings), max(crossings)


def _radial_interval(start, direction, radius):
    """Return the line-parameter range inside a disk or sphere"""
    a = direction @ direction
    c = start @ start - radius**2
    if a < 1e-24:
        return (-np.inf, np.inf) if c <= 0 else None
    b = 2 * (start @ direction)
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return None
    root = np.sqrt(discriminant)
    return (-b - root) / (2 * a), (-b + root) / (2 * a)


@dataclass(frozen=True)
class OpaqueGeometry:
    """Opaque shape at X_WG; dimensions are in meters.

    Box: (x, y, z); sphere: (radius,); cylinder: (radius, length).
    Cylinders follow local Z; halfspaces fill local z <= 0.
    """

    shape: str
    X_WG: RigidTransform
    dimensions: tuple = ()
    name: str = ''

    def __post_init__(self):
        """Validate the shape and its dimensions"""
        dimension_count = {'box': 3, 'sphere': 1, 'cylinder': 2, 'halfspace': 0}.get(self.shape)
        if dimension_count is None or len(self.dimensions) != dimension_count:
            raise ValueError('Unsupported shape or incorrect geometry dimensions.')
        if any(not np.isfinite(size) or size <= 0 for size in self.dimensions):
            raise ValueError('Geometry dimensions must be positive and finite.')

    def _intersection_intervals(self, start, direction):
        """Find where start + s * direction lies inside the local shape"""
        if self.shape == 'box':
            half_sizes = np.asarray(self.dimensions) / 2
            return [_axis_interval(position, step, -half_size, half_size)
                    for position, step, half_size in zip(start, direction, half_sizes)]
        if self.shape == 'sphere':
            return [_radial_interval(start, direction, self.dimensions[0])]
        if self.shape == 'cylinder':
            radius, length = self.dimensions
            return [_radial_interval(start[:2], direction[:2], radius),
                    _axis_interval(start[2], direction[2], -length / 2, length / 2)]
        return [_axis_interval(start[2], direction[2], -np.inf, 0)]

    def blocks_segment(self, camera_W, feature_W, endpoint_tolerance=1e-8):
        """Return True if the shape blocks the camera-to-feature segment"""
        world_to_shape = self.X_WG.inverse()
        start = world_to_shape @ np.asarray(camera_W, dtype=float)
        end = world_to_shape @ np.asarray(feature_W, dtype=float)
        intervals = self._intersection_intervals(start, end - start)
        if any(interval is None for interval in intervals):
            return False
        entry = max(interval[0] for interval in intervals)
        exit_fraction = min(interval[1] for interval in intervals)
        # Check only the open segment from camera (0) to feature (1).
        return bool(entry <= exit_fraction and exit_fraction > endpoint_tolerance
                    and entry < 1 - endpoint_tolerance)


def LineOfSight(camera_W, features_W, obstacles=()):
    """Return True for each finite feature with an unobstructed view"""
    obstacles = tuple(obstacles)
    clear = []
    for feature in features_W:
        if not np.isfinite(feature).all():
            clear.append(False)
            continue
        blocked = any(obstacle.blocks_segment(camera_W, feature) for obstacle in obstacles)
        clear.append(not blocked)
    return np.array(clear, dtype=bool)
