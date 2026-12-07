"""
Read drone frames and opaque shapes from the Drake scene
(produces the inputs for camera)
"""

import numpy as np
from pydrake.geometry import Box, Cylinder, HalfSpace, Sphere
from pydrake.math import RigidTransform, RotationMatrix

from utils.visibility import OpaqueGeometry


def ReportBodyFrame(plant, context, drone_body, drone_instance):
    """Center-of-mass frame B (forward/left/up) expressed in URDF frame D"""
    bodies = plant.GetBodyIndices(drone_instance)
    inertia = plant.CalcSpatialInertia(context, drone_body.body_frame(), bodies)
    rotation = RotationMatrix.MakeZRotation(np.pi / 2)
    return RigidTransform(rotation, inertia.get_com())


def _shape_info(shape):
    """Shape name and dimensions for the visibility model"""
    if isinstance(shape, Box):
        return 'box', (shape.width(), shape.depth(), shape.height())
    if isinstance(shape, Sphere):
        return 'sphere', (shape.radius(),)
    if isinstance(shape, Cylinder):
        return 'cylinder', (shape.radius(), shape.length())
    if isinstance(shape, HalfSpace):
        return 'halfspace', ()
    raise NotImplementedError(f'LOS is not implemented for {type(shape).__name__}.')


class SceneOccluders:
    """Cache opaque scene shapes, including the target and drone"""

    def __init__(self, inspector):
        """Read geometry used by the renderer for line-of-sight checks."""
        self.entries = []
        for geometry_id in inspector.GetAllGeometryIds():
            properties = inspector.GetPerceptionProperties(geometry_id)
            if properties is None:
                continue

            opacity = 1.0
            if properties.HasProperty('phong', 'diffuse'):
                opacity = properties.GetProperty('phong', 'diffuse').a()
            if opacity == 0:
                continue
            if opacity < 1:
                raise NotImplementedError('The LOS model assumes fully opaque geometry.')

            kind, dimensions = _shape_info(inspector.GetShape(geometry_id))
            name = inspector.GetName(geometry_id)
            self.entries.append((geometry_id, kind, dimensions, name))

    def at(self, query):
        """Return occluders at their current world poses"""
        obstacles = []
        for geometry_id, kind, dimensions, name in self.entries:
            pose = query.GetPoseInWorld(geometry_id)
            obstacles.append(OpaqueGeometry(kind, pose, dimensions, name))
        return obstacles
