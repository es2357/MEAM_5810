"""Run the FPV drone with keyboard control and optional flight recording."""

import argparse
from datetime import datetime
from itertools import count
from pathlib import Path
import webbrowser

import cv2
import numpy as np
from pydrake.common.schema import Transform
from pydrake.geometry import AddContactMaterial, HalfSpace, ProximityProperties, StartMeshcat
from pydrake.math import RigidTransform, RollPitchYaw
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import (
    AddMultibodyPlantSceneGraph, CoulombFriction, Propeller, PropellerInfo,
)
from pydrake.multibody.tree import ModelInstanceIndex
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder
from pydrake.systems.sensors import ApplyCameraConfig, CameraConfig, CameraInfo
from pydrake.visualization import AddDefaultVisualization, AddFrameTriadIllustration

from utils.camera import CameraIntrinsics, CameraMount, FPVCameraModel, TargetVisible
from utils.drake_scene import ReportBodyFrame, SceneOccluders
from utils.feature_detection import DetectMarkers, ReprojectionErrors
from plot.figure import PlotData
from utils.flight_control import KeyboardFlightController
from utils.marked_target import AddMarkedTarget, AddOcclusionWall, MarkedTarget
from utils.video import (
    CreateCameraPreview, WriteFeaturePoints, WriteObservedPoints, WriteVideoText,
)
from utils.xacro import XacroToURDF


# Camera settings: pixels, frames per second, and degrees.
camera_width = 640
camera_height = 480
camera_fps = 15
camera_fx = 250
camera_fy = 250
camera_tilt_degrees = 0.0  # Positive tilt points upward.
# Offset in frame B (forward/left/up), in meters; None keeps the lens position.
camera_offset_B = None

# Initial poses: world meters and roll/pitch/yaw radians.
drone_initial_position = [0.0, 0.0, 0.5]
drone_initial_rpy = RollPitchYaw(0.0, 0.0, 0.0)
target_initial_position = [1.0, 3.0, 0.0]

vid_file_name = 'fpv_camera.avi'
heading_file_name = 'camera_heading'
pixel_file_name = 'pixel_measurement'
data_file_name = 'model_data'
MOD_DIR = Path(__file__).resolve().parent / 'models'


def parse_arguments(argv=None):
    """Read options and validate settings before creating the scene."""
    parser = argparse.ArgumentParser(description='FPV drone teleoperation and flight recording')
    parser.add_argument('--frames', type=int, default=1, help='show body axes when nonzero')
    for name in ('video', 'figures', 'data'):
        parser.add_argument(f'--{name}', type=int, default=None,
                            help=f'(1) to save {name}; enabled by --record')
    parser.add_argument('--preview', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--interactive', action='store_true',
                        help='assisted keyboard flight (the default behavior)')
    parser.add_argument('--duration', type=float, help='simulation seconds; unlimited by default')
    parser.add_argument('--camera-tilt', type=float, default=camera_tilt_degrees,
                        help='fixed upward camera tilt in degrees')
    parser.add_argument('--obstacle', choices=('off', 'clear', 'partial', 'full'),
                        default='partial', help='gray wall placement; default partial')
    parser.add_argument('--record', action='store_true',
                        help='save measurements, raw images, video, and validation plots')
    parser.add_argument('--output', type=Path,
                        help='new trial directory; --record defaults to teleop/flight_TIMESTAMP')
    parser.add_argument('--start-position', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help='initial drone_base position in world meters')
    args = parser.parse_args(argv)

    if args.start_position is not None:
        if not np.isfinite(args.start_position).all() or args.start_position[2] < 0.25:
            parser.error('--start-position must be finite with Z at least 0.25 m')
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error('--duration must be a positive, finite number')
    if not np.isfinite(args.camera_tilt) or abs(args.camera_tilt) >= 90:
        parser.error('--camera-tilt must be finite and strictly between -90 and 90 degrees')
    for name in ('video', 'figures', 'data'):
        if getattr(args, name) is None:
            setattr(args, name, 1 if args.record else 0)
    if args.record and (args.data != 1 or args.figures != 1):
        parser.error('--record requires --data 1 and --figures 1 (both enabled automatically)')

    if args.record or args.output is not None or any(
            getattr(args, name) == 1 for name in ('video', 'figures', 'data')):
        if args.output is None:
            timestamp = datetime.now().strftime('flight_%Y%m%d_%H%M%S_%f')
            args.output = Path(__file__).resolve().parents[1] / 'teleop' / timestamp
        args.output = args.output.resolve()
        if any((args.output / name).exists()
               for name in ('model_data.npz', 'fpv_camera.avi', 'measurements.csv')):
            parser.error(f'Output already contains a trial: {args.output}. '
                         'Choose a new --output directory.')
    return args


def create_output_dirs(args):
    """Create only the folders requested by the output options."""
    if args.output is None:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.figures == 1:
        (args.output / 'figures').mkdir(exist_ok=True)
    if args.record:
        (args.output / 'images').mkdir(exist_ok=True)
    print(f'Trial outputs: {args.output}', flush=True)


class DroneSimulation:
    """Build the scene, advance flight control, and read camera measurements."""

    def __init__(self, args):
        """Create the drone, fixed target, camera, and simulator."""
        self.args = args
        self.initial_position = (drone_initial_position if args.start_position is None
                                 else args.start_position)
        self.builder = DiagramBuilder()
        print('\n=====CREATING PLANT=====')
        self.plant, self.scene_graph = AddMultibodyPlantSceneGraph(self.builder, time_step=0.0)
        self._add_scene()
        self.drone_body = self.plant.GetBodyByName('drone_base')
        self.drone_instance = self.plant.GetModelInstanceByName('drone')
        self._add_camera()
        if args.frames:
            self._add_frames()
        print('\n=====BUILDING MODEL=====')
        self._add_propellers()
        self._add_visualization()
        self.diagram = self.builder.Build()
        context = self.diagram.CreateDefaultContext()
        plant_context = self.plant.GetMyMutableContextFromRoot(context)
        self.plant.SetFreeBodyPose(
            plant_context, self.drone_body,
            RigidTransform(drone_initial_rpy, self.initial_position))

        inspector = self.scene_graph.model_inspector()
        self.target_features = self.marked_target.features_T
        self.occluders = SceneOccluders(inspector)
        self.target_labels = [
            int(inspector.GetPerceptionProperties(geometry).GetProperty('label', 'id'))
            for geometry in self.plant.GetVisualGeometriesForBody(self.target_body)
        ]
        gravity = np.linalg.norm(self.plant.gravity_field().gravity_vector())
        self.controller = KeyboardFlightController(
            self.plant, plant_context, self.drone_body, self.drone_instance,
            self.propeller_bodies, self.propeller_info, gravity)
        self.input_port = self.diagram.get_input_port(0)
        self.input_port.FixValue(context, self.controller.command(plant_context))
        print('\n=====BEGINNING SIMULATION=====')
        self.simulator = Simulator(self.diagram, context)
        self.simulator.Initialize()
        self.simulator.set_target_realtime_rate(1.0)
        self.camera = self.diagram.GetSubsystemByName('rgbd_sensor_drone_camera')

    def _add_scene(self):
        """Add the floor, drone, target board, and optional wall."""
        properties = ProximityProperties()
        AddContactMaterial(friction=CoulombFriction(0.7, 0.5), properties=properties)
        self.plant.RegisterCollisionGeometry(
            body=self.plant.world_body(), X_BG=RigidTransform.Identity(),
            shape=HalfSpace(), name='ground_collision', properties=properties)
        drone_urdf = XacroToURDF(str(MOD_DIR / 'FPVDrone.urdf.xacro'))
        Parser(self.plant).AddModelsFromString(drone_urdf, 'urdf')
        self.marked_target = MarkedTarget()
        self.target_body = AddMarkedTarget(self.plant, self.marked_target)
        self.plant.WeldFrames(self.plant.world_frame(), self.target_body.body_frame(),
                              RigidTransform(target_initial_position))

        self.obstacle_pose_W = None
        if self.args.obstacle != 'off':
            # Start the wall halfway between the drone and the board's center.
            target_center = (np.array(target_initial_position)
                             + [0., 0., self.marked_target.center_height])
            position = (np.array(self.initial_position) + target_center) / 2
            position[0] += {'clear': 1., 'partial': 0.23, 'full': 0.}[self.args.obstacle]
            position[2] = max(0.5, position[2])
            self.obstacle_pose_W = RigidTransform(position)
            wall = AddOcclusionWall(self.plant, collision=True)
            self.plant.WeldFrames(self.plant.world_frame(), wall.body_frame(), self.obstacle_pose_W)
        self.plant.Finalize()

    def _add_camera(self):
        """Use the same fixed mount for rendered images and pixel predictions."""
        camera_body = self.plant.GetBodyByName('drone_camera')
        context = self.plant.CreateDefaultContext()
        self.X_DB = ReportBodyFrame(self.plant, context, self.drone_body, self.drone_instance)
        X_DL = self.plant.CalcRelativeTransform(
            context, self.drone_body.body_frame(), camera_body.body_frame())
        offset = camera_offset_B
        if offset is None:
            offset = (self.X_DB.inverse() @ X_DL).translation()
        X_BC = CameraMount(offset, np.deg2rad(self.args.camera_tilt))
        X_LC = X_DL.inverse() @ self.X_DB @ X_BC
        config = CameraConfig()
        config.name = 'drone_camera'
        config.width, config.height, config.fps = camera_width, camera_height, camera_fps
        config.focal = CameraConfig.FocalLength(x=camera_fx, y=camera_fy)
        config.X_PB = Transform(X_LC)
        config.X_PB.base_frame = 'drone::drone_camera'
        config.rgb, config.depth, config.label = True, False, True
        ApplyCameraConfig(config=config, builder=self.builder, scene_graph=self.scene_graph)
        self.camera_config = config
        self.camera_model = FPVCameraModel(CameraIntrinsics.from_config(config), X_BC)

    def _add_frames(self):
        """Show coordinate axes on each body."""
        print('\n=====ADDING FRAMES=====')
        for index in range(self.plant.num_model_instances()):
            for body_index in self.plant.GetBodyIndices(ModelInstanceIndex(index)):
                AddFrameTriadIllustration(
                    scene_graph=self.scene_graph, plant=self.plant,
                    body=self.plant.get_body(body_index), length=0.15, radius=0.005)

    def _add_propellers(self):
        """Connect four motors with alternating spin directions."""
        self.propeller_bodies = [self.plant.GetBodyByName(f'drone_prop_{index}')
                                 for index in range(1, 5)]
        self.propeller_info = [
            PropellerInfo(body.index(), X_BP=RigidTransform.Identity(),
                          thrust_ratio=1.0, moment_ratio=0.1 * (-1)**index)
            for index, body in enumerate(self.propeller_bodies)
        ]
        propellers = self.builder.AddSystem(Propeller(self.propeller_info))
        self.builder.Connect(self.plant.get_body_poses_output_port(),
                              propellers.get_body_poses_input_port())
        self.builder.Connect(propellers.get_spatial_forces_output_port(),
                              self.plant.get_applied_spatial_force_input_port())
        self.builder.ExportInput(propellers.get_command_input_port(), 'propeller_thrusts')

    def _add_visualization(self):
        """Start Meshcat and open its browser view."""
        print('\n=====STARTING VISUALIZATION=====')
        self.meshcat = StartMeshcat()
        print(f'Open this URL in your browser: {self.meshcat.web_url()}', flush=True)
        if not webbrowser.open(self.meshcat.web_url(), new=2):
            print('Could not open a browser automatically. Open the URL above manually.', flush=True)
        AddDefaultVisualization(builder=self.builder, meshcat=self.meshcat)

    def advance_to(self, time):
        """Advance flight control at 100 Hz until the next camera frame."""
        context = self.simulator.get_mutable_context()
        plant_context = self.plant.GetMyContextFromRoot(context)
        while context.get_time() < time - 1e-10:
            self.input_port.FixValue(context, self.controller.command(plant_context))
            self.simulator.AdvanceTo(min(time, context.get_time() + 0.01))

    def read_frame(self, time):
        """Return an unannotated camera image and its measurements."""
        context = self.simulator.get_context()
        plant_context = self.plant.GetMyContextFromRoot(context)
        camera_context = self.camera.GetMyContextFromRoot(context)
        X_WD = self.plant.EvalBodyPoseInWorld(plant_context, self.drone_body)
        velocity = self.plant.EvalBodySpatialVelocityInWorld(plant_context, self.drone_body)
        rotation = X_WD.rotation().matrix()
        linear_velocity = velocity.translational()
        angular_velocity = velocity.rotational()
        angles = RollPitchYaw(rotation)
        X_WT = self.plant.EvalBodyPoseInWorld(plant_context, self.target_body)
        X_WB = X_WD @ self.X_DB
        query = self.scene_graph.get_query_output_port().Eval(
            self.scene_graph.GetMyContextFromRoot(context))
        measurement = self.camera_model.measure(
            X_WB, X_WT, self.target_features, self.occluders.at(query))
        body_velocity_W = (linear_velocity
                           + np.cross(angular_velocity, rotation @ self.X_DB.translation()))
        X_WC = self.camera_model.camera_pose(X_WB)
        rendered_pose = self.camera.body_pose_in_world_output_port().Eval(camera_context)
        rgba = self.camera.color_image_output_port().Eval(camera_context).data.copy()
        labels = self.camera.label_image_output_port().Eval(camera_context)
        # Detect markers before drawing predictions on the image.
        detections = DetectMarkers(rgba)
        sample = {
            'times': time,
            'camera_headings': X_WC.rotation().matrix()[:, 2].copy(),
            'drone_positions': X_WD.translation().copy(),
            'drone_rpys': [angles.roll_angle(), angles.pitch_angle(), angles.yaw_angle()],
            'drone_velocities': linear_velocity.copy(),
            'drone_w_velocities': (rotation.T @ np.array(angular_velocity)).copy(),
            'feature_pixels': measurement.pixels,
            'feature_ideal_pixels': measurement.ideal_pixels,
            'feature_positions_C': measurement.points_C,
            'feature_in_fov': measurement.in_fov,
            'feature_clear_los': measurement.clear_los,
            'feature_visible': measurement.visible,
            'camera_poses_W': X_WC.GetAsMatrix4(),
            'body_poses_W': X_WB.GetAsMatrix4(),
            'body_velocities_W': body_velocity_W,
            'body_angular_velocities_B': X_WB.rotation().matrix().T @ angular_velocity,
            'target_poses_W': X_WT.GetAsMatrix4(),
            'camera_pose_errors': np.linalg.norm(X_WC.GetAsMatrix4() - rendered_pose.GetAsMatrix4()),
            'rendered_target_visible': TargetVisible(labels.data, self.target_labels),
            'feature_observed_pixels': detections.pixels,
            'feature_detected': detections.detected,
            'feature_detection_area': detections.areas,
            'feature_detection_edge_clipped': detections.touches_image_edge,
            'feature_reprojection_errors': ReprojectionErrors(measurement, detections),
        }
        return rgba, sample

    def recording_metadata(self):
        """Return fixed camera, target, and obstacle settings."""
        intrinsics = self.camera_model.intrinsics
        return {
            'feature_ids': np.arange(len(self.target_features)),
            'target_features_T': self.target_features,
            'camera_intrinsics': intrinsics.matrix,
            'camera_resolution': np.array([camera_width, camera_height]),
            'camera_fps': camera_fps,
            'camera_clipping': np.array([intrinsics.near, intrinsics.far]),
            'camera_mount_BC': self.camera_model.X_BC.GetAsMatrix4(),
            'report_frame_DB': self.X_DB.GetAsMatrix4(),
            'camera_tilt_degrees': self.args.camera_tilt,
            'target_kind': 'rectangle',
            'marker_detection_available': True,
            'raw_images_saved': self.args.record,
            'obstacle_mode': self.args.obstacle,
            'obstacle_pose_W': (self.obstacle_pose_W.GetAsMatrix4()
                                if self.obstacle_pose_W is not None else np.full((4, 4), np.nan)),
        }


def open_video(args):
    """Open the requested video file, or return None."""
    if args.video != 1:
        return None
    path = args.output / vid_file_name
    video = cv2.VideoWriter(
        filename=str(path), apiPreference=0, fourcc=cv2.VideoWriter_fourcc(*'MJPG'),
        fps=camera_fps, frameSize=(camera_width, camera_height))
    if not video.isOpened():
        raise RuntimeError(f'Could not open video writer: {path}')
    return video


def create_preview(rgba, sample, controller, has_obstacle):
    """Draw feature markers and add the keyboard instructions."""
    rgba = WriteFeaturePoints(rgba, sample['feature_pixels'])
    rgba = WriteObservedPoints(rgba, sample['feature_observed_pixels'])
    feature_status = (f'Predicted features: {np.count_nonzero(sample["feature_visible"])}/'
                      f'{len(sample["feature_pixels"])}'
                      f'  |  Detected: {np.count_nonzero(sample["feature_detected"])}/4')
    instructions = [
        'W/S: forward/back  A/D: left/right  R/F: up/down',
        'Q/E: turn  Space: hold position  Esc: quit',
        f'Height: {sample["drone_positions"][2]:.2f} m  Goal height: {controller.target_position[2]:.2f} m',
        feature_status,
        'Yellow: predictions | White rings: RGB detections',
    ]
    if has_obstacle:
        instructions.append('Target: colored board | Obstacle: gray wall')
    preview = CreateCameraPreview(rgba, sample['rendered_target_visible'], sample['times'], instructions)
    return rgba, preview


def run_flight(simulation, args):
    """Display camera frames, handle keys, and collect requested measurements."""
    window = 'Drone camera - click here for keyboard controls'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    print('\nLive camera: click the camera window to focus it. Esc quits.', flush=True)
    print('W/S: forward/back | A/D: left/right | R/F: up/down | Q/E: turn left/right\n'
          'Each press moves the goal 0.1 m or turns 10 degrees. Hold to repeat.\n'
          'Space: hold current position. The controller stabilizes the drone.', flush=True)
    video = open_video(args)
    collect_results = args.data == 1 or args.figures == 1
    history = {}
    try:
        for frame in count():
            time = frame / camera_fps
            if args.duration is not None and time >= args.duration:
                break
            simulation.advance_to(time)
            rgba, sample = simulation.read_frame(time)
            if args.record:
                path = args.output / 'images' / f'{frame:06d}.png'
                if not cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)):
                    raise RuntimeError(f'Could not save raw image: {path}')
            if collect_results:
                for name, value in sample.items():
                    history.setdefault(name, []).append(value)

            rgba, preview = create_preview(
                rgba, sample, simulation.controller, simulation.obstacle_pose_W is not None)
            if video is not None:
                annotated = WriteVideoText(rgba.copy(), sample['rendered_target_visible'], time)
                video.write(cv2.cvtColor(annotated, cv2.COLOR_RGBA2BGR))
            cv2.imshow(window, cv2.cvtColor(preview, cv2.COLOR_RGBA2BGR))
            key = cv2.waitKey(1)
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            context = simulation.plant.GetMyContextFromRoot(simulation.simulator.get_context())
            simulation.controller.handle_key(key, context)
    except KeyboardInterrupt:
        print('\nSimulation stopped.', flush=True)
    finally:
        if video is not None:
            video.release()
        cv2.destroyAllWindows()
    return history


def save_results(simulation, args, history):
    """Save measurements, analysis, and requested figures."""
    print('\n=====SAVING RESULTS=====')
    if args.video == 1:
        print('Video saved!')
    # A display-only flight keeps no frame history.
    if not history:
        return
    data = {name: np.array(values) for name, values in history.items()}
    headings = data.pop('camera_headings')
    if args.data == 1:
        path = args.output / f'{data_file_name}.npz'
        np.savez(path, **data, **simulation.recording_metadata())
        print(f'Data saved: {path}', flush=True)
        if args.record:
            from plot.flight_analysis import AnalyzeFlight
            with np.load(path, allow_pickle=False) as saved:
                recording = {name: saved[name] for name in saved.files}
            AnalyzeFlight(recording, args.output, source=str(path))
            print(f'Trial CSV, summary, and validation plots saved: {args.output}', flush=True)
    if args.figures == 1:
        pixels = data['feature_pixels']
        figures = PlotData([data['times'], headings, pixels[:, :, 0], pixels[:, :, 1],
                            camera_width, camera_height])
        for figure, name in zip(figures, (heading_file_name, pixel_file_name)):
            figure.savefig(args.output / 'figures' / name, dpi=300, bbox_inches='tight')
        print('Figures saved!')


def print_camera_info(simulation):
    """Print the lens settings and target feature count."""
    config = simulation.camera_config
    info = CameraInfo(config.width, config.height, config.focal_x(), config.focal_y(),
                      *config.principal_point())
    print('\n=====CAMERA INFO=====')
    print('fx:', config.focal_x())
    print('fy:', config.focal_y())
    print('ux:', config.principal_point()[0])
    print('uy:', config.principal_point()[1])
    print('Horizontal FOV:', np.degrees(info.fov_x()), 'deg')
    print('Vertical FOV:', np.degrees(info.fov_y()), 'deg')
    print('Camera tilt:', simulation.args.camera_tilt, 'deg')
    print('Target features:', len(simulation.target_features))


def main(argv=None):
    """Set up, run, and save one keyboard-controlled flight."""
    args = parse_arguments(argv)
    create_output_dirs(args)
    simulation = DroneSimulation(args)
    history = run_flight(simulation, args)
    save_results(simulation, args, history)
    print_camera_info(simulation)


if __name__ == '__main__':
    main()
