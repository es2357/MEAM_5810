"""
FPV camera model 

- mounting position and tilt
- projecting 3D parker positions into pixes
- checking FOV and visibility

Frames: 
W = world; T = target; B = drone (forward/left/up at its center of mass);
C = camera (right/down/forward)
X_AB maps points from frame B to frame A
"""

from dataclasses import dataclass

import numpy as np
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.systems.sensors import CameraConfig

from utils.visibility import LineOfSight


def CameraMount(offset_B, tilt_radians=0.0):
    """Camera mount in drone coordinates; positive tilt points upward"""
    level_rotation = RotationMatrix([
        [0., 0., 1.],
        [-1., 0., 0.],
        [0., -1., 0.],
    ])
    rotation = level_rotation @ RotationMatrix.MakeXRotation(tilt_radians)
    return RigidTransform(rotation, np.asarray(offset_B, dtype=float))


def RectangleFeatures(width, height):
    """Rectangle corners in target XZ, starting at lower-left"""
    if width <= 0 or height <= 0:
        raise ValueError('Target width and height must be positive.')
    x, z = width / 2, height / 2
    return np.array([
        [-x, 0, -z],
        [x, 0, -z],
        [x, 0, z],
        [-x, 0, z],
    ])


@dataclass(frozen=True)
class CameraIntrinsics:
    """Image size, focal lengths, principal point, and depth limits"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float = 0.01
    far: float = 500.0

    def __post_init__(self):
        """Validate camera parameters"""
        if self.width <= 0 or self.height <= 0 or self.fx <= 0 or self.fy <= 0:
            raise ValueError('Resolution and focal lengths must be positive.')
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy, self.near, self.far]).all():
            raise ValueError('Camera parameters must be finite.')
        if not 0 <= self.near < self.far:
            raise ValueError('Clipping distances must satisfy 0 <= near < far.')

    @classmethod
    def from_config(cls, config):
        """Read intrinsics from a Drake camera configuration"""
        cx, cy = config.principal_point()
        return cls(
            width=config.width,
            height=config.height,
            fx=config.focal_x(),
            fy=config.focal_y(),
            cx=cx,
            cy=cy,
            near=config.clipping_near,
            far=config.clipping_far,
        )

    @property
    def matrix(self):
        """Camera calibration matrix K"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1.],
        ])

    @property
    def fov(self):
        """Horizontal and vertical field of view in radians"""
        horizontal = np.arctan((self.width - self.cx) / self.fx) + np.arctan(self.cx / self.fx)
        vertical = np.arctan((self.height - self.cy) / self.fy) + np.arctan(self.cy / self.fy)
        return horizontal, vertical

    def project(self, points_C):
        """Return ideal pixels and a field-of-view mask"""
        points = np.asarray(points_C, dtype=float).reshape(-1, 3)
        x, y, depth = points.T
        in_front = np.isfinite(points).all(axis=1) & (depth > 0)

        pixels = np.full((len(points), 2), np.nan)
        pixels[in_front, 0] = self.fx * x[in_front] / depth[in_front] + self.cx
        pixels[in_front, 1] = self.fy * y[in_front] / depth[in_front] + self.cy

        u, v = pixels.T
        in_image = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        in_depth = (depth >= self.near) & (depth <= self.far)
        return pixels, in_front & in_image & in_depth


@dataclass(frozen=True)
class FeatureMeasurements:
    """Per-feature predictions; invisible pixels are NaN"""

    points_W: np.ndarray
    points_C: np.ndarray
    ideal_pixels: np.ndarray
    in_fov: np.ndarray
    clear_los: np.ndarray
    visible: np.ndarray
    pixels: np.ndarray

    @property
    def visible_features(self):
        """Visible (feature ID, pixel coordinates) pairs"""
        return [(int(index), tuple(self.pixels[index]))
                for index in np.flatnonzero(self.visible)]


@dataclass(frozen=True)
class FPVCameraModel:
    """Camera intrinsics and a fixed mount on the drone"""

    intrinsics: CameraIntrinsics
    X_BC: RigidTransform

    def camera_pose(self, X_WB):
        """Camera pose in world coordinates"""
        return X_WB @ self.X_BC

    def measure(self, X_WB, X_WT, features_T, obstacles=()):
        """Project target features and mask points outside view or blocked"""
        features = np.asarray(features_T, dtype=float).reshape(-1, 3)
        X_WC = self.camera_pose(X_WB)

        # Target -> world -> camera coordinates
        points_W = (X_WT @ features.T).T
        points_C = (X_WC.inverse() @ points_W.T).T
        ideal_pixels, in_fov = self.intrinsics.project(points_C)
        clear_los = LineOfSight(X_WC.translation(), points_W, obstacles)
        visible = in_fov & clear_los
        pixels = ideal_pixels.copy()
        pixels[~visible] = np.nan
        return FeatureMeasurements(
            points_W, points_C, ideal_pixels, in_fov, clear_los, visible, pixels)


def CameraMeasure(config: CameraConfig, X_CW: RigidTransform, x_T: np.ndarray) -> tuple:
    """Project one world point; return (None, None) if outside view"""
    point = np.asarray(x_T, dtype=float)
    if len(point) == 3:
        point = np.append(point, 1)
    point_C = (X_CW.GetAsMatrix4() @ point)[:3]
    pixels, in_fov = CameraIntrinsics.from_config(config).project(point_C)
    return tuple(pixels[0]) if in_fov[0] else (None, None)


def TargetVisible(label_image: np.ndarray, target_labels) -> bool:
    """Whether the rendered label image contains any target pixels"""
    return bool(np.isin(label_image, list(target_labels)).any())
