"""
Analyze recorded flights and validate camera predictions
"""

import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PARTS = ('pixels', 'distance', 'tilt', 'fov', 'occlusion', 'accuracy')
COLORS = ('#d62728', '#229944', '#2864dc', '#bb33bb')
MAX_SPEED = 0.10  # m/s
MAX_ANGULAR_SPEED = 0.05  # rad/s
ALIGNMENT_TOLERANCE = 1.0  # degrees
TILT_BEARING_TOLERANCE = 0.1  # degrees
FRAME_FIELDS = {
    'times', 'drone_positions', 'drone_rpys', 'drone_velocities', 'drone_w_velocities',
    'feature_pixels', 'feature_ideal_pixels', 'feature_positions_C', 'feature_in_fov',
    'feature_clear_los', 'feature_visible', 'feature_observed_pixels', 'feature_detected',
    'feature_detection_area', 'feature_detection_edge_clipped', 'feature_reprojection_errors',
    'camera_poses_W', 'body_poses_W', 'body_velocities_W', 'body_angular_velocities_B',
    'target_poses_W', 'camera_pose_errors', 'rendered_target_visible', 'source_frame_indices',
}


def SelectFlight(data, start=None, end=None):
    """Select frames while preserving source times and image indices."""
    times = np.asarray(data['times'])
    mask = np.isfinite(times)
    if start is not None:
        mask &= times >= start
    if end is not None:
        mask &= times <= end
    if not mask.any():
        raise ValueError('No recorded frames in the selected time interval.')
    selected = {key: np.asarray(value)[mask] if key in FRAME_FIELDS else value
                for key, value in data.items()}
    if 'source_frame_indices' not in selected:
        selected['source_frame_indices'] = np.flatnonzero(mask)
    return selected


def FlightMetrics(data):
    """Compute pixel errors and distance/tilt eligibility."""
    required = ('times', 'feature_positions_C', 'feature_ideal_pixels', 'feature_observed_pixels',
                'feature_visible', 'feature_detected', 'feature_detection_edge_clipped',
                'body_velocities_W', 'body_angular_velocities_B', 'camera_intrinsics',
                'camera_tilt_degrees', 'target_features_T')
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError('Recording lacks required fields: ' + ', '.join(missing))
    if len(data['times']) == 0:
        raise ValueError('Recording contains no frames.')
    points = np.asarray(data['feature_positions_C'])
    if points.shape != (len(data['times']), 4, 3):
        raise ValueError('Expected four recorded target features per frame.')
    observed = data['feature_observed_pixels']
    predicted = data['feature_ideal_pixels']
    matched = (data['feature_visible'] & data['feature_detected']
               & ~data['feature_detection_edge_clipped'])
    errors = np.linalg.norm(observed - predicted, axis=-1)
    errors[~matched] = np.nan
    speed = np.linalg.norm(data['body_velocities_W'], axis=1)
    angular_speed = np.linalg.norm(data['body_angular_velocities_B'], axis=1)
    settled = (speed <= MAX_SPEED) & (angular_speed <= MAX_ANGULAR_SPEED)

    fx, fy = data['camera_intrinsics'][0, 0], data['camera_intrinsics'][1, 1]
    cy = data['camera_intrinsics'][1, 2]
    target_width = np.linalg.norm(data['target_features_T'][1] - data['target_features_T'][0])
    horizontal_span = np.abs(points[:, 1, 0] - points[:, 0, 0])
    bottom_depths = points[:, :2, 2]
    depth = bottom_depths.mean(axis=1)
    aligned = horizontal_span >= target_width * np.cos(np.deg2rad(ALIGNMENT_TOLERANCE))
    distance_valid = (settled & matched[:, :2].all(axis=1) & aligned
                      & (bottom_depths > 0).all(axis=1))
    width_observed = np.abs(observed[:, 1, 0] - observed[:, 0, 0])
    width_full = np.abs(predicted[:, 1, 0] - predicted[:, 0, 0])
    width_simple = np.divide(fx * target_width, depth,
                             out=np.full(len(depth), np.nan), where=depth > 0)

    # Remove mount tilt to check marker height at a level lens.
    tilt = np.deg2rad(float(data['camera_tilt_degrees']))
    baseline_y = np.cos(tilt) * points[:, :, 1] - np.sin(tilt) * points[:, :, 2]
    baseline_z = np.sin(tilt) * points[:, :, 1] + np.cos(tilt) * points[:, :, 2]
    baseline_angle = np.rad2deg(np.arctan2(baseline_y, baseline_z))
    tilt_valid = (settled & matched[:, 2:4].all(axis=1)
                  & (np.abs(baseline_angle[:, 2:4]) <= TILT_BEARING_TOLERANCE).all(axis=1)
                  & (baseline_z[:, 2:4] > 0).all(axis=1))
    return {
        'matched': matched,
        'errors': errors,
        'settled': settled,
        'depth': depth,
        'width_observed': width_observed,
        'width_full': width_full,
        'width_simple': width_simple,
        'distance_valid': distance_valid,
        'tilt_v_observed': observed[:, 2:4, 1].mean(axis=1),
        'tilt_v_full': predicted[:, 2:4, 1].mean(axis=1),
        'tilt_v_simple': float(cy + fy * np.tan(tilt)),
        'tilt_valid': tilt_valid,
        'baseline_vertical_bearing_degrees': baseline_angle,
        'feature_bearing_degrees': np.rad2deg(np.arctan2(points[:, :, 0], points[:, :, 2])),
    }


def _rmse(values):
    """Root-mean-square of finite values, or None."""
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if len(values) else None


def _save(figure, output, name):
    """Save PNG and PDF copies, then close the figure."""
    figure.tight_layout()
    figure.savefig(output / f'{name}.png', dpi=180, bbox_inches='tight')
    figure.savefig(output / f'{name}.pdf', bbox_inches='tight')
    plt.close(figure)


def _empty(axis, message):
    """Explain why a plot has no eligible samples."""
    axis.text(.5, .5, message, ha='center', va='center', transform=axis.transAxes, wrap=True)


def _flight_summary(data, metrics, source):
    """Summarize errors, visibility, and eligible samples."""
    times = data['times']
    finite_errors = metrics['errors'][np.isfinite(metrics['errors'])]
    agreement = data['feature_visible'] == data['feature_detected']
    non_edge = ~data['feature_detection_edge_clipped']
    detector_available = bool(data.get('marker_detection_available', True))
    distance_errors = metrics['width_observed'] - metrics['width_simple']
    tilt_errors = metrics['tilt_v_observed'] - metrics['tilt_v_simple']
    return {
        'source': source,
        'frames': len(times),
        'first_time_s': float(times[0]),
        'last_time_s': float(times[-1]),
        'matched_non_edge_features': int(len(finite_errors)),
        'reprojection_rmse_px': _rmse(finite_errors),
        'mean_error_px': float(finite_errors.mean()) if len(finite_errors) else None,
        'max_error_px': float(finite_errors.max()) if len(finite_errors) else None,
        'visibility_agreement': float(agreement.mean()) if detector_available else None,
        'visibility_agreement_non_edge': (float(agreement[non_edge].mean())
                                          if detector_available and non_edge.any() else None),
        'distance_law_samples': int(metrics['distance_valid'].sum()),
        'distance_law_rmse_px': _rmse(distance_errors[metrics['distance_valid']]),
        'tilt_degrees': float(data['camera_tilt_degrees']),
        'tilt_law_samples': int(metrics['tilt_valid'].sum()),
        'tilt_law_rmse_px': _rmse(tilt_errors[metrics['tilt_valid']]),
        'selection_rules': {
            'settled_max_speed_m_s': MAX_SPEED,
            'settled_max_angular_speed_rad_s': MAX_ANGULAR_SPEED,
            'distance_pair_ids': [0, 1],
            'distance_segment_alignment_tolerance_degrees': ALIGNMENT_TOLERANCE,
            'tilt_pair_ids': [2, 3],
            'tilt_zero_mount_vertical_bearing_tolerance_degrees': TILT_BEARING_TOLERANCE,
        },
        'notes': [
            'Full pinhole predictions use each actual recorded pose during motion.',
            'Simple distance/tilt laws use only matched, settled frames '
            'satisfying the stated geometric tolerances.',
            'Finite patches can remain visible with their center offscreen; '
            'raw visibility agreement includes these cases.',
            'Partially obstacle-covered patches can give biased centers, '
            'including during teleop transitions.',
            'Absent or image-edge-clipped matched measurements have NaN reprojection error.',
        ],
    }


def _write_measurements(data, metrics, output, source):
    """Write marker measurements; leave missing values blank."""
    times = data['times']
    image_base = Path(source).resolve().parent if source else output
    fields = ('sample', 'time_s', 'raw_image', 'feature_id', 'predicted_u', 'predicted_v',
              'observed_u', 'observed_v', 'optical_depth_m', 'horizontal_bearing_deg',
              'in_fov', 'clear_los', 'visible', 'detected', 'image_edge_clipped',
              'reprojection_error_px', 'settled', 'distance_law_eligible', 'tilt_law_eligible')
    with (output / 'measurements.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame, time in enumerate(times):
            sample = int(data['source_frame_indices'][frame])
            image_path = image_base / 'images' / f'{sample:06d}.png'
            image_reference = os.path.relpath(image_path, output) if image_path.is_file() else ''
            for feature_id in range(4):
                row = dict(
                    sample=sample,
                    time_s=time,
                    raw_image=image_reference,
                    feature_id=feature_id,
                    predicted_u=data['feature_ideal_pixels'][frame, feature_id, 0],
                    predicted_v=data['feature_ideal_pixels'][frame, feature_id, 1],
                    observed_u=data['feature_observed_pixels'][frame, feature_id, 0],
                    observed_v=data['feature_observed_pixels'][frame, feature_id, 1],
                    optical_depth_m=data['feature_positions_C'][frame, feature_id, 2],
                    horizontal_bearing_deg=metrics['feature_bearing_degrees'][frame, feature_id],
                    in_fov=int(data['feature_in_fov'][frame, feature_id]),
                    clear_los=int(data['feature_clear_los'][frame, feature_id]),
                    visible=int(data['feature_visible'][frame, feature_id]),
                    detected=int(data['feature_detected'][frame, feature_id]),
                    image_edge_clipped=int(
                        data['feature_detection_edge_clipped'][frame, feature_id]),
                    reprojection_error_px=metrics['errors'][frame, feature_id],
                    settled=int(metrics['settled'][frame]),
                    distance_law_eligible=int(metrics['distance_valid'][frame]),
                    tilt_law_eligible=int(metrics['tilt_valid'][frame]),
                )
                for key, value in row.items():
                    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                        row[key] = ''
                writer.writerow(row)


def _plot_pixels(data, figures):
    """Plot predicted and detected marker pixels."""
    times = data['times']
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for coordinate, axis, label in zip((0, 1), axes, ('u', 'v')):
        for feature_id, color in enumerate(COLORS):
            axis.plot(times, data['feature_pixels'][:, feature_id, coordinate],
                      color=color, linewidth=1, label=f'ID {feature_id}: model')
            axis.scatter(times, data['feature_observed_pixels'][:, feature_id, coordinate],
                          color=color, s=7, marker='x')
        axis.set_ylabel(f'{label} (px)')
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].set_title('Your flight: visible model predictions (lines), RGB detections (crosses)')
    axes[1].set_xlabel('Simulation time (s)')
    _save(figure, figures, 'feature_pixels')


def _plot_distance(data, metrics, figures):
    """Plot marker width against depth for eligible frames."""
    times = data['times']
    figure, axes = plt.subplots(3, 1, figsize=(8, 8),
                                gridspec_kw={'height_ratios': [2, 2, 1]})
    axes[2].sharex(axes[1])
    axes[0].plot(times, metrics['width_full'], label='Full model: actual pose')
    axes[0].scatter(times, metrics['width_observed'], s=7, label='RGB bottom-pair separation')
    axes[0].set(xlabel='Simulation time (s)', ylabel='Width (px)', title='Distance trial')
    axes[0].legend(fontsize=8)
    valid = metrics['distance_valid']
    if valid.any():
        depths = metrics['depth'][valid]
        curve_depth = np.linspace(depths.min(), depths.max(), 200)
        scale = (metrics['width_simple'][valid] * depths)[0]
        axes[1].plot(curve_depth, scale / curve_depth, color='black', label=r'$f_xL/Z$')
        axes[1].scatter(depths, metrics['width_observed'][valid],
                        s=10, label='Settled, aligned RGB samples')
        axes[1].legend(fontsize=8)
        residuals = metrics['width_observed'][valid] - metrics['width_simple'][valid]
        axes[2].scatter(depths, residuals, s=10)
    else:
        _empty(axes[1], 'No settled, aligned bottom-pair samples.\n'
                        'Hover with both markers visible; the upper plot still uses the full model.')
        _empty(axes[2], 'No eligible distance samples.')
    axes[1].set_ylabel('Width (px)')
    axes[2].axhline(0, color='gray', linewidth=.8)
    axes[2].set(xlabel='Mean bottom-pair optical depth Z (m)', ylabel='Error (px)',
                 title=r'Detected separation minus $f_xL/Z$')
    _save(figure, figures, 'distance')


def _plot_tilt(data, metrics, figures):
    """Plot vertical pixels and the fixed-tilt prediction."""
    times = data['times']
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(times, metrics['tilt_v_full'], label='Full model: actual pose')
    axis.scatter(times, metrics['tilt_v_observed'], s=8, label='RGB top-row mean')
    valid = metrics['tilt_valid']
    if valid.any():
        predicted = np.full(int(valid.sum()), metrics['tilt_v_simple'])
        axis.scatter(times[valid], predicted, s=12, marker='+', color='black',
                      label=r'$c_y+f_y\tan\alpha$: eligible samples')
    tilt = float(data['camera_tilt_degrees'])
    axis.set(xlabel='Simulation time (s)', ylabel='Vertical coordinate v (px)',
              title=f'Tilt trial: fixed mount {tilt:g} degrees; top markers 2,3')
    axis.legend(fontsize=8)
    _save(figure, figures, 'tilt')


def _plot_fov(data, metrics, figures):
    """Plot horizontal bearing and field-of-view counts."""
    times = data['times']
    figure, axes = plt.subplots(2, 1, figsize=(8, 6))
    for feature_id, color in enumerate(COLORS):
        in_front = data['feature_positions_C'][:, feature_id, 2] > 0
        bearing = metrics['feature_bearing_degrees'][:, feature_id]
        axes[0].scatter(bearing[in_front], data['feature_ideal_pixels'][in_front, feature_id, 0],
                        s=7, color=color, label=f'ID {feature_id}: model')
        axes[0].scatter(bearing[in_front], data['feature_observed_pixels'][in_front, feature_id, 0],
                        s=10, marker='x', color='black')
    if 'camera_resolution' in data:
        width = int(data['camera_resolution'][0])
    else:
        width = 2 * data['camera_intrinsics'][0, 2] + 1
    for boundary in (0, width):
        axes[0].axhline(boundary, color='gray', linestyle='--')
    axes[0].set(xlabel='Actual feature horizontal bearing (degrees)',
                 ylabel='u (px)', ylim=(-100, width + 100))
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].set_title('FOV: colored model points and black RGB crosses; dashed image bounds')
    axes[1].step(times, data['feature_in_fov'].sum(axis=1), where='post', label='Centers in FOV')
    axes[1].step(times, data['feature_detected'].sum(axis=1),
                  where='post', linestyle='--', label='Detected patches')
    axes[1].set(xlabel='Simulation time (s)', ylabel='Count', yticks=range(5))
    axes[1].legend(fontsize=8)
    _save(figure, figures, 'fov')


def _plot_occlusion(data, figures):
    """Plot field of view, line of sight, and detections."""
    times = data['times']
    figure, axes = plt.subplots(5, 1, figsize=(9, 8), sharex=True,
                                gridspec_kw={'height_ratios': [2, 1, 1, 1, 1]})
    for key, label, style in (('feature_in_fov', 'Inside FOV', ':'),
                              ('feature_visible', 'Model: FOV AND LOS', '-'),
                              ('feature_detected', 'RGB detected', '--')):
        axes[0].step(times, data[key].sum(axis=1), where='post', linestyle=style, label=label)
    axes[0].set(ylabel='Count', yticks=range(5),
                 title='Your flight: FOV, LOS, and actual marker detections')
    axes[0].legend(fontsize=8, ncol=3)
    states = (('feature_in_fov', 'FOV'), ('feature_clear_los', 'LOS'),
              ('feature_visible', 'FOV AND LOS'), ('feature_detected', 'RGB detected'))
    for axis, (key, label) in zip(axes[1:], states):
        axis.imshow(data[key].T, vmin=0, vmax=1, cmap='Blues', aspect='auto',
                    interpolation='nearest',
                    extent=(times[0] - .5 / 15, times[-1] + .5 / 15, 3.5, -.5))
        axis.set(ylabel=label, yticks=range(4))
    axes[-1].set_xlabel('Simulation time (s); heatmap rows are marker IDs')
    _save(figure, figures, 'occlusion')


def _plot_accuracy(data, metrics, figures):
    """Plot per-marker reprojection errors."""
    times = data['times']
    figure, axis = plt.subplots(figsize=(8, 4))
    for feature_id, color in enumerate(COLORS):
        axis.plot(times, metrics['errors'][:, feature_id], '.-', color=color,
                  markersize=2, linewidth=.7, label=f'ID {feature_id}')
    axis.set(xlabel='Simulation time (s)', ylabel='Reprojection error (px)',
              title='Your flight: independently detected vs. predicted feature centers',
              ylim=(0, None))
    axis.legend(ncol=4, fontsize=8)
    _save(figure, figures, 'accuracy')


def AnalyzeFlight(data, output, parts=PARTS, source=''):
    """Save a recording's summary, measurements, and selected plots."""
    output = Path(output)
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    data = SelectFlight(data)
    metrics = FlightMetrics(data)
    summary = _flight_summary(data, metrics, source)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    _write_measurements(data, metrics, output, source)

    if 'pixels' in parts:
        _plot_pixels(data, figures)
    if 'distance' in parts:
        _plot_distance(data, metrics, figures)
    if 'tilt' in parts:
        _plot_tilt(data, metrics, figures)
    if 'fov' in parts:
        _plot_fov(data, metrics, figures)
    if 'occlusion' in parts:
        _plot_occlusion(data, figures)
    if 'accuracy' in parts:
        _plot_accuracy(data, metrics, figures)
    return summary


def CompareTiltFlights(recordings, output):
    """Save statistics and a plot comparing fixed-tilt flights."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for source, data in recordings:
        metrics = FlightMetrics(data)
        selected = metrics['tilt_v_observed'][metrics['tilt_valid']]
        rows.append({
            'source': str(source),
            'tilt_degrees': float(data['camera_tilt_degrees']),
            'eligible_samples': len(selected),
            'predicted_v': metrics['tilt_v_simple'],
            'observed_v_mean': float(selected.mean()) if len(selected) else None,
            'observed_v_std': float(selected.std()) if len(selected) else None,
        })
    with (output / 'tilt_comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    figure, axis = plt.subplots(figsize=(7, 4))
    for row in sorted(rows, key=lambda row: row['tilt_degrees']):
        axis.scatter(row['tilt_degrees'], row['predicted_v'], marker='+', color='black')
        if row['eligible_samples']:
            axis.errorbar(row['tilt_degrees'], row['observed_v_mean'], yerr=row['observed_v_std'],
                           fmt='o', color='#1f77b4', capsize=4)
    axis.plot([], [], '+', color='black', label=r'$c_y+f_y\tan\alpha$')
    axis.plot([], [], 'o', color='#1f77b4',
               label='Your eligible RGB samples: mean and standard deviation')
    if not any(row['eligible_samples'] for row in rows):
        _empty(axis, 'No eligible samples: hover with top markers at lens height.\n'
                     "See each recording's full-model tilt graph instead.")
    axis.set(xlabel='Fixed mounting tilt (degrees)', ylabel='Top-row vertical coordinate v (px)',
              title='Comparison of your teleop tilt trials')
    axis.legend(fontsize=8)
    _save(figure, output, 'tilt_comparison')
    return rows
