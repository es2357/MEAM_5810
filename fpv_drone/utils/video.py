"""
Camera annotations and a preview with text outside the camera image
"""

import numpy as np
import cv2


STATUS_HEIGHT = 36
PANEL_COLOR = (24, 28, 35, 255)  # RGBA
TEXT_COLOR = (235, 240, 245, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text_scale(text, available_width, preferred=0.55):
    width = cv2.getTextSize(text, FONT, preferred, 1)[0][0]
    return preferred * min(1.0, available_width / max(width, 1))


def _draw_status(rgba, target_visible, t):
    """Draw each label once and measure the timestamp before placing it."""
    width = rgba.shape[1]
    rgba[:STATUS_HEIGHT] = PANEL_COLOR
    time_text = f'Time: {t:.1f} s'
    scale = _text_scale(time_text, width // 3)
    time_width = cv2.getTextSize(time_text, FONT, scale, 1)[0][0]
    time_x = width - 12 - time_width
    cv2.putText(rgba, time_text, (time_x, 24), FONT, scale,
                TEXT_COLOR, 1, cv2.LINE_AA)

    status = 'Target: visible' if target_visible else 'Target: out of view'
    color = (80, 230, 130, 255) if target_visible else (255, 105, 100, 255)
    scale = _text_scale(status, time_x - 24)
    cv2.putText(rgba, status, (12, 24), FONT, scale, color, 1, cv2.LINE_AA)
    return rgba


def WriteVideoText(rgba, target_visible: bool, t: float):
    """Add a status bar to a saved video frame without changing its size."""
    return _draw_status(rgba, target_visible, t)


def CreateCameraPreview(rgba, target_visible: bool, t: float, instructions):
    """Keep camera pixels intact between separate status and controls panels."""
    height, width = rgba.shape[:2]
    line_height = 24
    footer_height = 20 + line_height * len(instructions) if instructions else 0
    preview = np.empty((height + STATUS_HEIGHT + footer_height, width, 4), dtype=rgba.dtype)
    preview[:] = PANEL_COLOR
    preview[STATUS_HEIGHT:STATUS_HEIGHT + height] = rgba
    _draw_status(preview, target_visible, t)
    for i, text in enumerate(instructions):
        scale = _text_scale(text, width - 24, preferred=0.5)
        y = STATUS_HEIGHT + height + 24 + i * line_height
        cv2.putText(preview, text, (12, y), FONT, scale,
                    TEXT_COLOR, 1, cv2.LINE_AA)
    return preview


def WriteVideoPoint(rgba, coords: tuple):
    """Mark the projected base point when it lies inside the image."""
    if coords[0] is None or coords[1] is None:
        return rgba
    cv2.circle(rgba, (int(coords[0]), int(coords[1])), 15,
               (0, 0, 0, 255), -1, cv2.LINE_AA)
    return rgba


def WriteFeaturePoints(rgba, pixels):
    """Draw the model's visible feature predictions, indexed from zero."""
    for j, (u, v) in enumerate(pixels):
        if not np.isfinite([u, v]).all():
            continue
        center = (int(round(u)), int(round(v)))
        cv2.circle(rgba, center, 5, (255, 220, 40, 255), -1, cv2.LINE_AA)
        x = min(max(center[0] + 8, 0), rgba.shape[1] - 18)
        y = min(max(center[1] - 8, 16), rgba.shape[0] - 4)
        cv2.rectangle(rgba, (x - 2, y - 13), (x + 13, y + 3), PANEL_COLOR, -1)
        cv2.putText(rgba, str(j), (x, y), FONT, 0.4, TEXT_COLOR, 1, cv2.LINE_AA)
    return rgba


def WriteObservedPoints(rgba, pixels):
    """White rings show centers independently extracted from raw RGB."""
    for u, v in pixels:
        if np.isfinite([u, v]).all():
            cv2.circle(rgba, (int(round(u)), int(round(v))), 10,
                       (255, 255, 255, 255), 1, cv2.LINE_AA)
    return rgba

