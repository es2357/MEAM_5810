"""
Detect colored markers from RGB(A) images and compare their pixel positions
"""

from dataclasses import dataclass

import cv2
import numpy as np


# OpenCV hue ranges from 0 to 179; red wraps around both ends
HUE_BANDS = (
    ((0, 10), (170, 179)),  # red
    ((45, 85),),           # green
    ((100, 130),),         # blue
    ((140, 165),),         # magenta
)


@dataclass(frozen=True)
class MarkerDetections:
    """Marker centers and flags, order: red, green, blue, magenta """

    pixels: np.ndarray
    detected: np.ndarray
    areas: np.ndarray
    touches_image_edge: np.ndarray
    quadrilateral: np.ndarray


def _quadrilateral_center(mask):
    """Return a quadrilateral's diagonal intersection, or None"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
        return None

    a, b, c, d = polygon[:, 0, :].astype(float)
    diagonals = np.column_stack((c - a, b - d))
    if abs(np.linalg.det(diagonals)) <= 1e-8:
        return None
    fraction, _ = np.linalg.solve(diagonals, b - a)
    return a + fraction * (c - a)


def DetectMarkers(rgb, min_area=6):
    """Find the largest red, green, blue, and magenta patches in RGB(A)"""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
        raise ValueError('Expected a uint8 RGB or RGBA image, not BGR.')
    if min_area < 1:
        raise ValueError('min_area must be at least one pixel.')
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]), cv2.COLOR_RGB2HSV)
    height, width = hsv.shape[:2]
    pixels = np.full((4, 2), np.nan)
    detected = np.zeros(4, dtype=bool)
    areas = np.zeros(4, dtype=int)
    touches_edge = np.zeros(4, dtype=bool)
    quadrilateral = np.zeros(4, dtype=bool)

    for marker_id, bands in enumerate(HUE_BANDS):
        mask = np.zeros((height, width), dtype=np.uint8)
        for min_hue, max_hue in bands:
            mask |= cv2.inRange(hsv, (min_hue, 110, 45), (max_hue, 255, 255))

        component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if component_count <= 1:
            continue
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[largest, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        detected[marker_id] = True
        areas[marker_id] = area
        pixels[marker_id] = centroids[largest]
        x, y, box_width, box_height = stats[largest, :4]
        touches_edge[marker_id] = (
            x == 0 or y == 0 or x + box_width == width or y + box_height == height)
        if touches_edge[marker_id]:
            continue

        component_mask = np.uint8(labels == largest) * 255
        center = _quadrilateral_center(component_mask)
        if center is not None:
            pixels[marker_id] = center
            quadrilateral[marker_id] = True

    return MarkerDetections(pixels, detected, areas, touches_edge, quadrilateral)


def ReprojectionErrors(measurement, detections):
    """Pixel errors for visible detections away from image edges; otherwise NaN"""
    valid = measurement.visible & detections.detected & ~detections.touches_image_edge
    offsets = detections.pixels[valid] - measurement.ideal_pixels[valid]
    errors = np.full(len(valid), np.nan)
    errors[valid] = np.linalg.norm(offsets, axis=1)
    return errors
