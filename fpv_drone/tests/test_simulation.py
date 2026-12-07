"""Check simulation options, recording, and window cleanup."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import FPVDroneDrake as app


class ArgumentTest(unittest.TestCase):
    def test_default_flight_needs_no_output_directory(self):
        args = app.parse_arguments([])
        self.assertIsNone(args.output)
        self.assertEqual((args.video, args.figures, args.data), (0, 0, 0))
        self.assertEqual(args.obstacle, 'partial')

    def test_record_enables_outputs_and_creates_trial_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Path(directory) / 'trial'
            args = app.parse_arguments(['--record', '--output', str(trial)])
            self.assertEqual((args.video, args.figures, args.data), (1, 1, 1))
            self.assertFalse(trial.exists())
            with redirect_stdout(io.StringIO()):
                app.create_output_dirs(args)
            self.assertTrue((trial / 'images').is_dir())
            self.assertTrue((trial / 'figures').is_dir())

    def test_invalid_settings_are_rejected(self):
        cases = [
            ['--duration', '0'], ['--duration', 'nan'], ['--camera-tilt', '90'],
            ['--start-position', '0', '0', '0.1'],
            ['--start-position', 'nan', '0', '1'],
            ['--record', '--data', '0'], ['--record', '--figures', '0'],
        ]
        for argv in cases:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    app.parse_arguments(argv)
                self.assertEqual(error.exception.code, 2)

    def test_existing_recording_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'model_data.npz').touch()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                app.parse_arguments(['--output', directory])
            self.assertEqual(error.exception.code, 2)


class FrameLoopTest(unittest.TestCase):
    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(redirect_stdout(io.StringIO()))
        for name in ('namedWindow', 'imshow'):
            patches.enter_context(patch.object(app.cv2, name))
        patches.enter_context(patch.object(app.cv2, 'waitKey', return_value=27))
        patches.enter_context(patch.object(app.cv2, 'getWindowProperty', return_value=1))
        self.closed = patches.enter_context(patch.object(app.cv2, 'destroyAllWindows'))
        self.imwrite = patches.enter_context(patch.object(app.cv2, 'imwrite', return_value=True))

        self.image = np.zeros((480, 640, 4), dtype=np.uint8)
        self.image[:, :, 3] = 255
        pixels = np.array([[20., 20.], [40., 20.], [40., 40.], [20., 40.]])
        sample = {
            'times': 0., 'drone_positions': np.array([0., 0., .5]),
            'feature_pixels': pixels, 'feature_observed_pixels': pixels + 3,
            'feature_visible': np.ones(4, dtype=bool),
            'feature_detected': np.ones(4, dtype=bool),
            'rendered_target_visible': True,
        }
        self.simulation = Mock(
            controller=SimpleNamespace(target_position=np.array([0., 0., .5])),
            obstacle_pose_W=None,
        )
        self.simulation.read_frame.return_value = self.image, sample

    def test_raw_images_are_saved_before_annotations(self):
        expected = self.image.copy()
        with tempfile.TemporaryDirectory() as directory:
            args = app.parse_arguments(['--record', '--video', '0', '--output', directory])
            history = app.run_flight(self.simulation, args)
            self.assertEqual(history['times'], [0.])
            self.assertEqual(Path(self.imwrite.call_args.args[0]).name, '000000.png')
            np.testing.assert_array_equal(self.imwrite.call_args.args[1], expected)
        self.closed.assert_called_once()

    def test_default_display_does_not_retain_frame_history(self):
        history = app.run_flight(self.simulation, app.parse_arguments([]))
        self.assertEqual(history, {})
        self.imwrite.assert_not_called()
        self.closed.assert_called_once()

    def test_video_and_window_close_after_capture_error(self):
        self.simulation.read_frame.side_effect = RuntimeError('capture failed')
        video = Mock()
        with tempfile.TemporaryDirectory() as directory:
            args = app.parse_arguments(['--video', '1', '--output', directory])
            with patch.object(app, 'open_video', return_value=video):
                with self.assertRaisesRegex(RuntimeError, 'capture failed'):
                    app.run_flight(self.simulation, args)
        video.release.assert_called_once()
        self.closed.assert_called_once()


if __name__ == '__main__':
    unittest.main()
