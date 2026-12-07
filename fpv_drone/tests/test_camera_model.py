"""Analytical checks for the supplied FPV measurement model, equations 1-25."""

from pathlib import Path
import sys
import unittest

import numpy as np
from pydrake.math import RigidTransform, RollPitchYaw, RotationMatrix
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph
from pydrake.systems.framework import DiagramBuilder

MODEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_DIR))
from utils.camera import CameraIntrinsics, CameraMount, FPVCameraModel, RectangleFeatures
from utils.drake_scene import ReportBodyFrame, SceneOccluders
from utils.marked_target import AddMarkedTarget, MarkedTarget
from utils.visibility import OpaqueGeometry, LineOfSight
from utils.xacro import XacroToURDF


class MathematicalCameraTest(unittest.TestCase):
    def setUp(self):
        self.intrinsics = CameraIntrinsics(640, 480, 500, 500, 320, 240)
        self.model = FPVCameraModel(self.intrinsics, CameraMount([0, 0, 0]))

    def test_target_width_is_focal_length_times_width_over_depth(self):
        features = RectangleFeatures(0.8, 0.4)
        for depth in (2., 4., 8.):
            target = RigidTransform(RotationMatrix.MakeZRotation(np.pi/2), [depth, 0, 0])
            result = self.model.measure(RigidTransform(), target, features)
            self.assertTrue(result.visible.all())
            self.assertAlmostEqual(np.ptp(result.pixels[:, 0]), 500 * 0.8 / depth)

    def test_upward_tilt_shifts_level_target_down_by_fy_tan_alpha(self):
        for angle in (-0.2, 0., 0.2):
            model = FPVCameraModel(self.intrinsics, CameraMount([0, 0, 0], angle))
            result = model.measure(RigidTransform(), RigidTransform([5, 0, 0]), [[0, 0, 0]])
            self.assertAlmostEqual(result.pixels[0, 1], 240 + 500 * np.tan(angle))
            np.testing.assert_allclose(model.X_BC.rotation().matrix()[:, 2],
                                       [np.cos(angle), 0, np.sin(angle)], atol=1e-15)

    def test_bearing_obeys_pinhole_projection_and_fov_boundary(self):
        half_fov = np.arctan(640 / 1000)
        for bearing in (-half_fov - 1e-4, -0.3, 0., 0.3, half_fov + 1e-4):
            position = [5 * np.cos(bearing), -5 * np.sin(bearing), 0]
            result = self.model.measure(RigidTransform(), RigidTransform(position), [[0, 0, 0]])
            self.assertAlmostEqual(result.ideal_pixels[0, 0], 320 + 500 * np.tan(bearing))
            self.assertEqual(bool(result.in_fov[0]), abs(bearing) < half_fov)

    def test_clipping_and_depth(self):
        _, in_fov = self.intrinsics.project([[0, 0, -1], [0, 0, 0], [0, 0, 0.005],
                                             [0, 0, 2], [0, 0, 501]])
        np.testing.assert_array_equal(in_fov, [False, False, False, True, False])

    def test_equation_22_matches_inverse_pose_for_general_motion(self):
        body = RigidTransform(RollPitchYaw(0.2, -0.3, 0.5), [1, 2, 3])
        target = RigidTransform(RollPitchYaw(-0.1, 0.4, 0.3), [5, -2, 4])
        model = FPVCameraModel(self.intrinsics, CameraMount([0.075, 0.01, -0.004], 0.3))
        features = RectangleFeatures(0.6, 0.4)
        result = model.measure(body, target, features)
        expected = (body @ model.X_BC).inverse() @ (target @ features.T)
        np.testing.assert_allclose(result.points_C, expected.T, atol=1e-14)

    def test_fov_and_occlusion_are_independent_measurement_gates(self):
        wall = OpaqueGeometry('box', RigidTransform([2, 0, 0]), (0.2, 2, 2))
        result = self.model.measure(RigidTransform(), RigidTransform([5, 0, 0]), [[0, 0, 0]], [wall])
        self.assertTrue(result.in_fov[0])
        self.assertFalse(result.clear_los[0])
        self.assertFalse(result.visible[0])
        self.assertTrue(np.isnan(result.pixels).all())
        self.assertEqual(result.visible_features, [])
        moved = OpaqueGeometry('box', RigidTransform([2, 3, 0]), (0.2, 2, 2))
        clear = self.model.measure(RigidTransform(), RigidTransform([5, 0, 0]), [[0, 0, 0]], [moved])
        self.assertTrue(clear.visible[0])
        self.assertEqual(clear.visible_features, [(0, (320., 240.))])


class LineOfSightTest(unittest.TestCase):
    def test_solids_block_between_endpoints_but_not_beyond_target(self):
        for shape, size in [('box', (1, 1, 1)), ('sphere', (0.5,)), ('cylinder', (0.5, 1))]:
            with self.subTest(shape=shape):
                solid = OpaqueGeometry(shape, RigidTransform([2, 0, 0]), size)
                self.assertTrue(solid.blocks_segment([0, 0, 0], [4, 0, 0]))
                self.assertFalse(solid.blocks_segment([0, 0, 0], [1, 0, 0]))
                self.assertFalse(solid.blocks_segment([0, 0, 0], [-4, 0, 0]))
                self.assertFalse(solid.blocks_segment([0, 0, 2], [4, 0, 2]))

    def test_oriented_box(self):
        box = OpaqueGeometry('box', RigidTransform(RotationMatrix.MakeZRotation(np.pi/2),
                                                  [2, 0, 0]), (4, 0.2, 1))
        self.assertTrue(box.blocks_segment([0, 1, 0], [4, 1, 0]))
        self.assertFalse(box.blocks_segment([0, 3, 0], [4, 3, 0]))

    def test_target_surface_endpoint_and_self_occlusion(self):
        board = OpaqueGeometry('box', RigidTransform([0, 3, 0.5]), (1, 0.02, 1))
        np.testing.assert_array_equal(LineOfSight([0, 1, 0.5],
                                                [[0, 2.99, 0.5], [0, 3.01, 0.5]], [board]),
                                      [True, False])

    def test_halfspace_and_camera_starting_inside_solid(self):
        ground = OpaqueGeometry('halfspace', RigidTransform())
        self.assertFalse(ground.blocks_segment([0, 0, 1], [0, 0, 0]))
        self.assertTrue(ground.blocks_segment([0, 0, 1], [0, 0, -1]))
        sphere = OpaqueGeometry('sphere', RigidTransform(), (1,))
        self.assertTrue(sphere.blocks_segment([0, 0, 0], [3, 0, 0]))


class SceneConventionTest(unittest.TestCase):
    def test_body_frame_mount_and_marked_target_surface_features(self):
        builder = DiagramBuilder()
        plant, scene = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
        parser = Parser(plant)
        drone, = parser.AddModelsFromString(XacroToURDF(str(MODEL_DIR / 'models/FPVDrone.urdf.xacro')), 'urdf')
        marked_target = MarkedTarget()
        target = AddMarkedTarget(plant, marked_target)
        plant.WeldFrames(plant.world_frame(), target.body_frame(), RigidTransform([0, 3, 0]))
        plant.Finalize()
        diagram = builder.Build()
        root = diagram.CreateDefaultContext()
        context = plant.GetMyMutableContextFromRoot(root)
        body = plant.GetBodyByName('drone_base')
        camera = plant.GetBodyByName('drone_camera')
        X_DB = ReportBodyFrame(plant, context, body, drone)
        center_W = plant.CalcCenterOfMassPositionInWorld(context, [drone])
        np.testing.assert_allclose((plant.EvalBodyPoseInWorld(context, body) @ X_DB).translation(),
                                   center_W, atol=1e-14)
        np.testing.assert_allclose(X_DB.rotation().matrix()[:, 0], [0, 1, 0], atol=1e-15)
        X_DL = plant.CalcRelativeTransform(context, body.body_frame(), camera.body_frame())
        X_BC = CameraMount((X_DB.inverse() @ X_DL).translation())
        np.testing.assert_allclose((X_DB @ X_BC).GetAsMatrix4(), X_DL.GetAsMatrix4(), atol=1e-15)

        inspector = scene.model_inspector()
        X_WT = plant.EvalBodyPoseInWorld(context, target)
        features_W = (X_WT @ marked_target.features_T.T).T
        query = scene.get_query_output_port().Eval(scene.GetMyContextFromRoot(root))
        obstacles = SceneOccluders(inspector).at(query)
        self.assertTrue(LineOfSight([0, 1, marked_target.center_height], features_W, obstacles).all())
        self.assertFalse(LineOfSight([0, 5, marked_target.center_height], features_W, obstacles).any())


if __name__ == '__main__':
    unittest.main()
