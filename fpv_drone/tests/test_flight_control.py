"""Exercise keyboard flight through the drone's actual multibody dynamics."""

from pathlib import Path
import sys
import unittest

import numpy as np
from pydrake.math import RigidTransform, RollPitchYaw
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, Propeller, PropellerInfo
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder

MODEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_DIR))
from utils.flight_control import KeyboardFlightController
from utils.xacro import XacroToURDF


class FlightControlTest(unittest.TestCase):
    def setUp(self):
        builder = DiagramBuilder()
        self.plant, _ = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
        model, = Parser(self.plant).AddModelsFromString(
            XacroToURDF(str(MODEL_DIR / 'models/FPVDrone.urdf.xacro')), 'urdf')
        bodies = [self.plant.GetBodyByName(f'drone_prop_{i}') for i in range(1, 5)]
        info = [PropellerInfo(body.index(), moment_ratio=0.1 * (-1)**i)
                for i, body in enumerate(bodies)]
        self.plant.Finalize()
        propellers = builder.AddSystem(Propeller(info))
        builder.Connect(self.plant.get_body_poses_output_port(),
                        propellers.get_body_poses_input_port())
        builder.Connect(propellers.get_spatial_forces_output_port(),
                        self.plant.get_applied_spatial_force_input_port())
        builder.ExportInput(propellers.get_command_input_port(), 'propeller_thrusts')
        self.diagram = builder.Build()
        context = self.diagram.CreateDefaultContext()
        plant_context = self.plant.GetMyMutableContextFromRoot(context)
        self.body = self.plant.GetBodyByName('drone_base')
        self.plant.SetFreeBodyPose(plant_context, self.body, RigidTransform([0, 0, 0.8]))
        self.controller = KeyboardFlightController(
            self.plant, plant_context, self.body, model, bodies, info, 9.81)
        self.input = self.diagram.get_input_port(0)
        self.input.FixValue(context, self.controller.command(plant_context))
        self.simulator = Simulator(self.diagram, context)
        self.simulator.Initialize()

    def plant_context(self):
        return self.plant.GetMyContextFromRoot(self.simulator.get_context())

    def press(self, key, times=1):
        for _ in range(times):
            self.controller.handle_key(ord(key), self.plant_context())

    def advance(self, seconds):
        context = self.simulator.get_mutable_context()
        end = context.get_time() + seconds
        while context.get_time() < end - 1e-10:
            commands = self.controller.command(self.plant_context())
            self.assertTrue(np.isfinite(commands).all())
            self.assertTrue((commands >= 0).all())
            self.assertTrue((commands <= self.controller.max_command).all())
            self.input.FixValue(context, commands)
            self.simulator.AdvanceTo(min(end, context.get_time() + 0.01))

    def position(self):
        return self.plant.EvalBodyPoseInWorld(self.plant_context(), self.body).translation()

    def test_hover(self):
        self.advance(5)
        np.testing.assert_allclose(self.position(), [0, 0, 0.8], atol=2e-4)

    def test_forward_climb_and_turn(self):
        self.press('w', 5)
        self.press('r', 3)
        self.press('q', 3)
        self.advance(6)
        np.testing.assert_allclose(self.position(), [0, 0.5, 1.1], atol=0.04)
        rotation = self.plant.EvalBodyPoseInWorld(self.plant_context(), self.body).rotation()
        self.assertAlmostEqual(RollPitchYaw(rotation).yaw_angle(), np.deg2rad(30), delta=0.02)

    def test_right_backward_and_descend(self):
        self.press('d', 4)
        self.press('s', 3)
        self.press('f', 2)
        self.advance(6)
        np.testing.assert_allclose(self.position(), [0.4, -0.3, 0.6], atol=0.04)

    def test_space_holds_current_position(self):
        self.press('w', 8)
        self.advance(0.8)
        self.press(' ')
        hold_position = self.position().copy()
        self.advance(5)
        np.testing.assert_allclose(self.position(), hold_position, atol=0.04)
        velocity = self.plant.EvalBodySpatialVelocityInWorld(self.plant_context(), self.body)
        self.assertLess(np.linalg.norm(velocity.translational()), 0.03)


if __name__ == '__main__':
    unittest.main()
