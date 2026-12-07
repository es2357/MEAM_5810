"""Independent extraction of teleop target markers from RGB images."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.feature_detection import DetectMarkers


class MarkerDetectionTest(unittest.TestCase):
    def test_color_ids_are_recovered_without_geometry_or_predictions(self):
        image = np.full((150, 200, 3), 25, dtype=np.uint8)
        centers = ((30, 110), (150, 110), (150, 30), (30, 30))
        for center, rgb in zip(centers, ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 0, 255))):
            x, y = center
            image[y-8:y+9, x-8:x+9] = rgb
        image[1, 1] = (255, 0, 0)  # isolated noise must not displace feature 0
        result = DetectMarkers(image)
        self.assertTrue(result.detected.all())
        self.assertFalse(result.touches_image_edge.any())
        np.testing.assert_allclose(result.pixels, centers)
        rgba = np.dstack((image, np.full(image.shape[:2], 255, dtype=np.uint8)))
        np.testing.assert_allclose(DetectMarkers(rgba).pixels, result.pixels)

    def test_projective_center_comes_from_diagonals_not_area_centroid(self):
        image = np.zeros((200, 220, 3), dtype=np.uint8)
        corners = np.float32([[40, 40], [170, 60], [125, 170], [65, 125]])
        cv2.fillConvexPoly(image, corners.astype(int), (255, 0, 0))
        homography = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), corners)
        expected = cv2.perspectiveTransform(np.float32([[[.5, .5]]]), homography)[0, 0]
        result = DetectMarkers(image)
        self.assertTrue(result.quadrilateral[0])
        self.assertLess(np.linalg.norm(result.pixels[0] - expected), .8)
        moments = cv2.moments(np.uint8(image[:, :, 0] > 0))
        centroid = np.array([moments['m10'], moments['m01']]) / moments['m00']
        self.assertGreater(np.linalg.norm(centroid - expected), 3.)

    def test_clipped_component_and_missing_marker_are_distinguished(self):
        image = np.zeros((50, 80, 3), dtype=np.uint8)
        image[10:25, :7] = (255, 0, 0)
        result = DetectMarkers(image)
        self.assertTrue(result.detected[0])
        self.assertTrue(result.touches_image_edge[0])
        self.assertFalse(result.quadrilateral[0])
        self.assertFalse(result.detected[1:].any())
        self.assertTrue(np.isnan(result.pixels[1:]).all())

    def test_red_hue_wrap_and_minimum_component_area(self):
        hsv = np.zeros((50, 80, 3), dtype=np.uint8)
        hsv[10:20, 10:20] = (179, 255, 255)
        hsv[30, 30] = (60, 255, 255)
        result = DetectMarkers(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
        np.testing.assert_array_equal(result.detected, [True, False, False, False])


if __name__ == '__main__':
    unittest.main()
