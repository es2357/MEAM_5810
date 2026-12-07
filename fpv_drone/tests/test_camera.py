"""Regressions for target-point projection and object visibility."""

from pathlib import Path
import sys
import unittest

import numpy as np
from pydrake.math import RigidTransform, RollPitchYaw
from pydrake.systems.sensors import CameraConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.camera import CameraMeasure, TargetVisible


class CameraTest(unittest.TestCase):
    def setUp(self):
        self.config = CameraConfig()
        self.config.width = 640
        self.config.height = 480
        self.config.focal = CameraConfig.FocalLength(x=500, y=500)

    def test_front_point_projects_to_image_center(self):
        actual = CameraMeasure(self.config, RigidTransform(), np.array([0., 0., 2.]))
        np.testing.assert_allclose(actual, [319.5, 239.5])

    def test_offscreen_point(self):
        actual = CameraMeasure(self.config, RigidTransform(), np.array([2., 0., 1.]))
        self.assertEqual(actual, (None, None))

    def test_points_on_or_behind_camera_are_not_visible(self):
        for point in ([0., 0., 0.], [0., 0., -1.], [np.nan, 0., 1.]):
            with self.subTest(point=point), np.errstate(all='raise'):
                actual = CameraMeasure(self.config, RigidTransform(), np.array(point))
                self.assertEqual(actual, (None, None))

    def test_target_can_be_visible_when_base_is_below_image(self):
        camera_pose = RigidTransform(RollPitchYaw(-np.pi / 2, 0, 0), [0, 0, 1.15])
        base = CameraMeasure(self.config, camera_pose.inverse(), np.array([0., 1., 0.]))
        top = CameraMeasure(self.config, camera_pose.inverse(), np.array([0., 1., 1.]))
        self.assertEqual(base, (None, None))
        self.assertIsNotNone(top[0])
        labels = np.full((480, 640, 1), 32766, dtype=np.int16)
        labels[360:, 250:390] = 7  # a partially visible target
        self.assertTrue(TargetVisible(labels, [7]))

    def test_other_objects_and_background_do_not_count_as_target(self):
        labels = np.array([[32766, 1, 2], [2, 1, 32766]], dtype=np.int16)
        self.assertFalse(TargetVisible(labels, [7]))

    def test_target_with_multiple_visual_geometries(self):
        labels = np.array([[32766, 1], [8, 1]], dtype=np.int16)
        self.assertTrue(TargetVisible(labels, [7, 8]))
        self.assertFalse(TargetVisible(labels, []))


if __name__ == '__main__':
    unittest.main()
