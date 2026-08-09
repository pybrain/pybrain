__author__ = 'Frank Sehnke, sehnke@in.tum.de and Marcus Grum'

import os.path

import pybrain
from numpy import array
from pybrain.rl.environments.mujoco import MuJoCoEnvironment, sensors, actuators


class JohnnieEnvironment(MuJoCoEnvironment):

    def __init__(self, render=False, realtime=False, **kwargs):
        MuJoCoEnvironment.__init__(self, render, realtime, **kwargs)
        # os.path.dirname rather than imp.find_module, which Python 3.12 removed
        self.loadXODE(os.path.join(os.path.dirname(pybrain.__file__),
                                   'rl/environments/ode/models/johnnie.xode'))

        self.addSensor(sensors.JointSensor())
        self.addSensor(sensors.JointVelocitySensor())
        self.addActuator(actuators.JointActuator())

        self.actLen = self.indim
        self.obsLen = len(self.getSensors())
        # ArmLeft, ArmRight, Hip, PevelLeft, PevelRight, TibiaLeft, TibiaRight,
        # KneeLeft, KneeRight, FootLeft, FootRight
        self.tourqueList = array([0.2, 0.2, 0.2, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5],)
        self.cHighList = array([1.0, 1.0, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 0.25, 0.25],)
        self.cLowList = array([-0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.25, -0.25],)
        self.stepsPerAction = 1
