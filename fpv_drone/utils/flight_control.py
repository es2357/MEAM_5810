"""
Keyboard controls of drone
"""

import numpy as np


POSITION_STEP = 0.1  # m
YAW_STEP = np.deg2rad(10)
MIN_HEIGHT = 0.25  # m
MAX_ACCELERATION = 2.0  # m/s²
POSITION_GAIN = 2.5
VELOCITY_GAIN = 3.0
ATTITUDE_GAIN = 64.0
ANGULAR_RATE_GAIN = 16.0


class KeyboardFlightController:
    """Track keyboard goals; body +Y faces forward and +X faces right."""

    def __init__(self, plant, context, body, model_instance,
                 propeller_bodies, propeller_info, gravity):
        """Initialize hover goals, inertia, and motor mixing."""
        self.plant = plant
        self.body = body
        self.gravity = gravity
        pose = plant.EvalBodyPoseInWorld(context, body)
        self.target_position = pose.translation().copy()
        rotation = pose.rotation().matrix()
        self.target_yaw = np.arctan2(rotation[1, 0], rotation[0, 0])

        inertia = plant.CalcSpatialInertia(
            context, body.body_frame(), plant.GetBodyIndices(model_instance))
        self.mass = inertia.get_mass()
        center = inertia.get_com()
        centered_inertia = inertia.Shift(center).CalcRotationalInertia()
        self.inertia = centered_inertia.CopyToFullMatrix3()
        self.mixer = self._build_mixer(context, propeller_bodies, propeller_info, center)
        self.max_command = 2.5 * self.mass * gravity / 4

    def _build_mixer(self, context, propeller_bodies, propeller_info, center):
        """Map motor commands to thrust and body torque"""
        columns = []
        for prop_body, info in zip(propeller_bodies, propeller_info):
            propeller_pose = self.plant.CalcRelativeTransform(
                context, self.body.body_frame(), prop_body.body_frame()) @ info.X_BP
            axis = propeller_pose.rotation().matrix()[:, 2]
            if not np.allclose(axis, [0, 0, 1], atol=1e-6):
                raise ValueError('This controller requires parallel, upward propellers.')
            force = info.thrust_ratio * axis
            offset = propeller_pose.translation() - center
            torque = np.cross(offset, force) + info.moment_ratio * axis
            columns.append([force[2], *torque])
        mixer = np.column_stack(columns)
        if mixer.shape != (4, 4) or np.linalg.matrix_rank(mixer) != 4:
            raise ValueError('The drone needs four independently controllable propellers.')
        return mixer

    def handle_key(self, key, context):
        """Move or turn the goal; Space holds the current pose."""
        if key < 0 or key > 255:
            return
        key = chr(key).lower()
        pose = self.plant.EvalBodyPoseInWorld(context, self.body)
        rotation = pose.rotation().matrix()
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        forward = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        up = np.array([0., 0., 1.])
        directions = {
            'w': forward, 's': -forward,
            'a': -right, 'd': right,
            'r': up, 'f': -up,
        }
        if key in directions:
            self.target_position += POSITION_STEP * directions[key]
            self.target_position[2] = max(MIN_HEIGHT, self.target_position[2])
        elif key in ('q', 'e'):
            turn = YAW_STEP if key == 'q' else -YAW_STEP
            yaw_goal = self.target_yaw + turn
            self.target_yaw = np.arctan2(np.sin(yaw_goal), np.cos(yaw_goal))
        elif key == ' ':
            self.target_position = pose.translation().copy()
            self.target_position[2] = max(MIN_HEIGHT, self.target_position[2])
            self.target_yaw = yaw

    def _desired_force(self, position, velocity):
        """Position feedback plus gravity compensation"""
        acceleration = (POSITION_GAIN * (self.target_position - position)
                        - VELOCITY_GAIN * velocity)
        horizontal_acceleration = np.linalg.norm(acceleration[:2])
        if horizontal_acceleration > MAX_ACCELERATION:
            acceleration[:2] *= MAX_ACCELERATION / horizontal_acceleration
        acceleration[2] = np.clip(acceleration[2], -MAX_ACCELERATION, MAX_ACCELERATION)
        return self.mass * (acceleration + [0, 0, self.gravity])

    def _desired_torque(self, rotation, angular_velocity, force):
        """Align thrust with the desired force while tracking heading."""
        z_axis = force / np.linalg.norm(force)
        heading_axis = np.array([np.cos(self.target_yaw), np.sin(self.target_yaw), 0.])
        y_axis = np.cross(z_axis, heading_axis)
        y_axis /= np.linalg.norm(y_axis)
        x_axis = np.cross(y_axis, z_axis)
        desired_rotation = np.column_stack([x_axis, y_axis, z_axis])
        error_matrix = (desired_rotation.T @ rotation
                        - rotation.T @ desired_rotation) / 2
        attitude_error = np.array(
            [error_matrix[2, 1], error_matrix[0, 2], error_matrix[1, 0]])
        angular_acceleration = (-ATTITUDE_GAIN * attitude_error
                                - ANGULAR_RATE_GAIN * angular_velocity)
        angular_momentum = self.inertia @ angular_velocity
        return (self.inertia @ angular_acceleration
                + np.cross(angular_velocity, angular_momentum))

    def command(self, context):
        """Return motor commands clipped to the allowed thrust range"""
        pose = self.plant.EvalBodyPoseInWorld(context, self.body)
        rotation = pose.rotation().matrix()
        velocity = self.plant.EvalBodySpatialVelocityInWorld(context, self.body)
        force = self._desired_force(pose.translation(), velocity.translational())
        angular_velocity = rotation.T @ velocity.rotational()
        torque = self._desired_torque(rotation, angular_velocity, force)
        thrust = force @ rotation[:, 2]
        commands = np.linalg.solve(self.mixer, [thrust, *torque])
        return np.clip(commands, 0.0, self.max_command)
