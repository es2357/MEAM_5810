"""Plot saved flight measurements and compare fixed camera tilts."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

# Save plots without opening windows.
matplotlib.use('Agg')

from plot.flight_analysis import AnalyzeFlight, CompareTiltFlights, PARTS, SelectFlight


def create_parser():
    """Define recording, time-range, and plot options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings', type=Path, nargs='+',
                        help='model_data.npz files or trial directories')
    parser.add_argument('--output', type=Path,
                        help='analysis directory; defaults to the first trial directory')
    parser.add_argument('--part', choices=PARTS, nargs='+', default=list(PARTS))
    parser.add_argument('--start-time', type=float, help='first simulation time to include')
    parser.add_argument('--end-time', type=float, help='last simulation time to include')
    return parser


def load_recording(path, start=None, end=None):
    """Load a trial directory or NPZ file and select its time range."""
    if path.is_dir():
        path = path / 'model_data.npz'
    with np.load(path, allow_pickle=False) as saved:
        data = {name: saved[name] for name in saved.files}
    return path.resolve(), SelectFlight(data, start, end)


def main(argv=None):
    """Load recordings and save the requested analysis."""
    parser = create_parser()
    args = parser.parse_args(argv)
    if args.start_time is not None and args.end_time is not None and args.start_time > args.end_time:
        parser.error('--start-time must be at most --end-time')
    if len(args.recordings) > 1 and args.part != ['tilt']:
        parser.error('Multiple recordings are supported with --part tilt; '
                     'analyze other trials individually.')
    try:
        flights = [load_recording(path, args.start_time, args.end_time)
                   for path in args.recordings]
        source, data = flights[0]
        output = args.output.resolve() if args.output else source.parent
        if len(flights) > 1:
            for row in CompareTiltFlights(flights, output):
                print(f"{row['source']}: {row['eligible_samples']} eligible samples "
                      f"at {row['tilt_degrees']:g} degrees")
        else:
            summary = AnalyzeFlight(data, output, parts=args.part, source=str(source))
            print(f"Frames: {summary['frames']}; "
                  f"reprojection RMSE: {summary['reprojection_rmse_px']} px")
        print(f'Analysis saved: {output}')
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Cannot analyze recording: {error}\n')


if __name__ == '__main__':
    main()
