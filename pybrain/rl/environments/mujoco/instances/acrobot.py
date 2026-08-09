__author__ = 'Frank Sehnke, sehnke@in.tum.de and Marcus Grum'

import os.path

import pybrain
from pybrain.rl.environments.mujoco import MuJoCoEnvironment, sensors, actuators


class AcrobotEnvironment(MuJoCoEnvironment):

    def __init__(self, render=False, realtime=False, **kwargs):
        MuJoCoEnvironment.__init__(self, render, realtime, **kwargs)
        # os.path.dirname rather than imp.find_module, which Python 3.12 removed
        self.loadXODE(os.path.join(os.path.dirname(pybrain.__file__),
                                   'rl/environments/ode/models/acrobot.xode'))

        self.addSensor(sensors.JointSensor())
        self.addSensor(sensors.JointVelocitySensor())
        self.addActuator(actuators.JointActuator())

        self.actLen = self.indim
        self.obsLen = len(self.getSensors())
        self.stepsPerAction = 1
