"""Regression checks for honest selection and error statistics on user flights."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from pydrake.math import RigidTransform, RotationMatrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.camera import CameraIntrinsics, CameraMount, FPVCameraModel, RectangleFeatures
from plot.flight_analysis import AnalyzeFlight, CompareTiltFlights, FlightMetrics, SelectFlight


def recording(tilt=0., yaw=0., height=.7):
    intrinsics = CameraIntrinsics(640, 480, 500., 500., 319.5, 239.5)
    model = FPVCameraModel(intrinsics, CameraMount([0, 0, 0], np.deg2rad(tilt)))
    features = RectangleFeatures(.8, .6) + [0, 0, .4]
    body = RigidTransform(RotationMatrix.MakeZRotation(np.deg2rad(yaw)), [0, 0, height])
    target = RigidTransform(RotationMatrix.MakeZRotation(np.pi/2), [3, 0, 0])
    measured = model.measure(body, target, features)
    repeat = lambda value: np.repeat(np.asarray(value)[None], 4, axis=0)
    return {
        'times': np.arange(4, dtype=float), 'target_features_T': features,
        'camera_intrinsics': intrinsics.matrix, 'camera_tilt_degrees': np.array(tilt),
        'body_velocities_W': np.zeros((4, 3)), 'body_angular_velocities_B': np.zeros((4, 3)),
        'feature_positions_C': repeat(measured.points_C), 'feature_pixels': repeat(measured.pixels),
        'feature_ideal_pixels': repeat(measured.ideal_pixels),
        'feature_observed_pixels': repeat(measured.ideal_pixels + [.3, -.4]),
        'feature_visible': repeat(measured.visible), 'feature_detected': repeat(measured.visible),
        'feature_in_fov': repeat(measured.in_fov), 'feature_clear_los': repeat(measured.clear_los),
        'feature_detection_edge_clipped': np.zeros((4, 4), dtype=bool),
        'marker_detection_available': np.array(True),
    }


class FlightAnalysisTest(unittest.TestCase):
    def test_missing_and_clipped_observations_do_not_become_zero_errors(self):
        data = recording()
        data['feature_detected'][1, 0] = False
        data['feature_observed_pixels'][1, 0] = np.nan
        data['feature_detection_edge_clipped'][2, 1] = True
        metrics = FlightMetrics(data)
        self.assertTrue(np.isnan(metrics['errors'][1, 0]))
        self.assertTrue(np.isnan(metrics['errors'][2, 1]))
        np.testing.assert_allclose(metrics['errors'][np.isfinite(metrics['errors'])], .5)

    def test_cropping_preserves_calibration_and_original_frame_indices(self):
        data = recording()
        selected = SelectFlight(data, 1., 2.)
        np.testing.assert_array_equal(selected['times'], [1., 2.])
        np.testing.assert_array_equal(selected['source_frame_indices'], [1, 2])
        np.testing.assert_array_equal(selected['target_features_T'], data['target_features_T'])
        np.testing.assert_array_equal(selected['camera_intrinsics'], data['camera_intrinsics'])
        cropped_again = SelectFlight(selected, 2., 2.)
        np.testing.assert_array_equal(cropped_again['source_frame_indices'], [2])
        with self.assertRaisesRegex(ValueError, 'No recorded frames'):
            SelectFlight(data, 10., 20.)

    def test_width_law_requires_alignment_and_settled_motion(self):
        level = recording()
        metrics = FlightMetrics(level)
        self.assertTrue(metrics['distance_valid'].all())
        np.testing.assert_allclose(metrics['width_observed'], 500 * .8 / 3)
        self.assertFalse(FlightMetrics(recording(yaw=20.))['distance_valid'].any())
        level['body_velocities_W'][:] = [1, 0, 0]
        moving = FlightMetrics(level)
        self.assertFalse(moving['distance_valid'].any())
        np.testing.assert_allclose(moving['errors'], .5)  # full model still evaluated

    def test_tilt_law_requires_the_evaluated_row_at_zero_mount_lens_height(self):
        aligned = FlightMetrics(recording(tilt=10., height=.7))
        self.assertTrue(aligned['tilt_valid'].all())
        np.testing.assert_allclose(aligned['tilt_v_full'], 239.5 + 500 * np.tan(np.deg2rad(10.)))
        misaligned = FlightMetrics(recording(tilt=10., height=.9))
        self.assertFalse(misaligned['tilt_valid'].any())
        np.testing.assert_allclose(misaligned['errors'], .5)

    def test_csv_retains_missing_values_and_summary_uses_only_matched_features(self):
        data = recording()
        data['feature_detected'][0, 0] = False
        data['feature_observed_pixels'][0, 0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            summary = AnalyzeFlight(data, directory, parts=())
            self.assertEqual(summary['matched_non_edge_features'], 15)
            self.assertAlmostEqual(summary['reprojection_rmse_px'], .5)
            with (Path(directory)/'measurements.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 16)
            self.assertEqual(rows[0]['observed_u'], '')
            self.assertEqual(rows[0]['reprojection_error_px'], '')
            self.assertEqual(rows[0]['raw_image'], '')

    def test_tilt_comparison_keeps_unusable_trials_without_inventing_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = CompareTiltFlights([
                ('aligned.npz', recording(tilt=0.)),
                ('wrong_height.npz', recording(tilt=10., height=.9))], directory)
            self.assertEqual(rows[0]['eligible_samples'], 4)
            self.assertAlmostEqual(rows[0]['observed_v_mean'], 239.1)
            self.assertEqual(rows[1]['eligible_samples'], 0)
            self.assertIsNone(rows[1]['observed_v_mean'])


if __name__ == '__main__':
    unittest.main()
