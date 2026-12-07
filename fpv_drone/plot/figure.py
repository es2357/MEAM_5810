"""
Plot camera headings and predicted target pixels
"""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np


def _format_plot(figure, axis, title, ylabel):
    """Apply shared titles, labels, legend, and grid"""
    figure.suptitle(title, fontsize=15)
    axis.set(xlabel=r'Time ($s$)', ylabel=ylabel, title='(Simulation)')
    axis.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axis.grid()


def PlotData(plotdata: list) -> tuple[Figure, Figure]:
    """Return heading and pixel figures for saving"""
    times, headings, u_pixels, v_pixels, camera_width, camera_height = plotdata

    heading_figure, heading_axis = plt.subplots()
    for component, name in enumerate('xyz'):
        heading_axis.plot(times, headings[:, component], label=f'${name}$')
    _format_plot(heading_figure, heading_axis, 'Camera Heading in World Frame',
                 'Camera heading component')

    u_pixels = np.asarray(u_pixels, dtype=float).reshape(len(times), -1)
    v_pixels = np.asarray(v_pixels, dtype=float).reshape(len(times), -1)
    pixel_figure, pixel_axis = plt.subplots()
    for feature_id in range(u_pixels.shape[1]):
        pixel_axis.plot(times, u_pixels[:, feature_id], label=f'u (feature {feature_id})')
        pixel_axis.plot(times, v_pixels[:, feature_id], label=f'v (feature {feature_id})',
                        linestyle='--')
    for limit, label, color in ((camera_width, 'Camera width', 'blue'),
                                (camera_height, 'Camera height', 'green')):
        pixel_axis.hlines(limit, times[0], times[-1], label=label, color=color,
                          linestyles='--')
    pixel_axis.axhline(0, color='black')

    missing_indices = np.flatnonzero(~np.isfinite(u_pixels).any(axis=1)).tolist()
    for start, end in VBinIdx(missing_indices):
        pixel_axis.axvspan(times[start], times[end], color='red', alpha=0.5)
    _format_plot(pixel_figure, pixel_axis, 'Predicted Target Feature Measurements',
                 r'Target pixel measurements ($px$)')
    return heading_figure, pixel_figure


def VBinIdx(idx: list) -> list:
    """Group consecutive indices; a trailing singleton ends at -1"""
    if not idx:
        return []

    blocks = [[idx[0], idx[0]]]
    for index in idx[1:]:
        if index == blocks[-1][1] + 1:
            blocks[-1][1] = index
        else:
            blocks.append([index, index])
    if blocks[-1][0] == blocks[-1][1]:
        blocks[-1][1] = -1
    return blocks

