"""
A planar, four-color calibration target

camera model predicts pixel locations and 
color detector finds them in the image

"""

from dataclasses import dataclass

import numpy as np
from pydrake.geometry import Box
from pydrake.math import RigidTransform
from pydrake.multibody.plant import CoulombFriction
from pydrake.multibody.tree import SpatialInertia, UnitInertia

from utils.camera import RectangleFeatures


MARKER_NAMES = ('red', 'green', 'blue', 'magenta')
MARKER_RGB = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (1., 0., 1.))


@dataclass(frozen=True)
class MarkedTarget:
    """Meters; width/height are marker spacing.
    Frame T: bottom center, marked face toward -Y.
    Front-view order: lower-left, lower-right, upper-right, upper-left.
    """

    width: float = 0.8
    height: float = 0.6
    marker_size: float = 0.08
    margin: float = 0.10
    thickness: float = 0.02
    marker_thickness: float = 0.002

    def __post_init__(self):
        """Validate dimensions and marker spacing."""
        values = (self.width, self.height, self.marker_size, self.margin,
                  self.thickness, self.marker_thickness)
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError('Target dimensions must be finite and positive.')
        if self.marker_size >= min(self.width, self.height):
            raise ValueError('Markers must not overlap.')
        if self.margin < self.marker_size / 2:
            raise ValueError('The board margin must contain each marker.')

    @property
    def center_height(self):
        """Board center height above its base."""
        return self.height / 2 + self.margin

    @property
    def front_y(self):
        """Marker front-face Y coordinate."""
        return -self.thickness / 2 - self.marker_thickness

    @property
    def features_T(self):
        """Marker front-face centers in frame T."""
        return RectangleFeatures(self.width, self.height) + [0, self.front_y, self.center_height]


def AddMarkedTarget(plant, target=MarkedTarget()):
    """Add and return the free target body before Finalize."""
    instance = plant.AddModelInstance('target')
    width = target.width + 2 * target.margin
    height = target.height + 2 * target.margin
    com = np.array([0., 0., target.center_height])
    inertia = UnitInertia.SolidBox(width, target.thickness, height).ShiftFromCenterOfMass(-com)
    body = plant.AddRigidBody('target_base', instance, SpatialInertia(5., com, inertia))
    board_pose = RigidTransform(com)
    
    plant.RegisterVisualGeometry(body, board_pose, Box(width, target.thickness, height),
                                 'target_board', [0.12, 0.12, 0.12, 1.])
    plant.RegisterCollisionGeometry(body, board_pose, Box(width, target.thickness, height),
                                    'target_board_collision', CoulombFriction(0.7, 0.5))
    for j, point in enumerate(target.features_T):
        # Offset from the marker's front face to its center.
        center = point + [0., target.marker_thickness / 2, 0.]
        plant.RegisterVisualGeometry(
            body, RigidTransform(center),
            Box(target.marker_size, target.marker_thickness, target.marker_size),
            f'marker_{j}_{MARKER_NAMES[j]}', [*MARKER_RGB[j], 1.])
    return body


def AddOcclusionWall(plant, collision=False):
    """Add and return a free wall with optional collisions."""
    instance = plant.AddModelInstance('occluder')
    shape = Box(0.65, 0.04, 1.0)
    body = plant.AddRigidBody('occluder', instance, SpatialInertia(
        1., np.zeros(3), UnitInertia.SolidBox(shape.width(), shape.depth(), shape.height())))
    plant.RegisterVisualGeometry(body, RigidTransform(), shape, 'occlusion_wall',
                                 [0.3, 0.34, 0.4, 1.])
    if collision:
        plant.RegisterCollisionGeometry(body, RigidTransform(), shape, 'occlusion_wall_collision',
                                        CoulombFriction(0.7, 0.5))
    return body
