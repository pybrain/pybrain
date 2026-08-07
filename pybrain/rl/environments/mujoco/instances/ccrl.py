__author__ = 'Frank Sehnke, sehnke@in.tum.de and Marcus Grum'

import os.path

import pybrain
from numpy import array, asarray
from pybrain.rl.environments.mujoco import MuJoCoEnvironment, sensors, actuators


class CCRLEnvironment(MuJoCoEnvironment):
    """The CCRL gripper arm, reaching for a glass or a plate.

    Beyond the plain environment this counts contacts each step, which the task
    reads to tell whether the hand is touching the object and whether anything
    is resting on the table. ODE collected those in its _near_callback while
    building contact joints; MuJoCo has already solved the contacts by the time
    a step returns, so they are simply read out of data.contact.
    """

    def __init__(self, xodeFile="ccrlGlas.xode", render=False, realtime=False, **kwargs):
        MuJoCoEnvironment.__init__(self, render, realtime, **kwargs)
        self.pert = asarray([0.0, 0.0, 0.0])
        # os.path.dirname rather than imp.find_module, which Python 3.12 removed
        self.loadXODE(os.path.join(os.path.dirname(pybrain.__file__),
                                   'rl/environments/ode/models', xodeFile))

        self.addSensor(sensors.JointSensor())
        self.addSensor(sensors.JointVelocitySensor())
        self.addActuator(actuators.JointActuator())

        self.actLen = self.indim
        self.obsLen = len(self.getSensors())
        self.tourqueList = array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  1.0, 1.0, 0.8, 0.8, 0.8, 0.5, 0.5, 0.1],)
        self.cHighList = array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0,
                                0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.9],)
        self.cLowList = array([-1.0, -1.0, -1.0, -1.5, -1.0, -1.0, -1.0, -0.7,
                               -1.0, 0.0, -1.0, -1.5, -1.0, -1.0, -1.0, 0.0],)
        self.stepsPerAction = 1

        self.tableSum = 0
        self.glasSum = 0

    def _geomName(self, geomId):
        import mujoco
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geomId) or ''

    def _countContacts(self):
        """Reproduce the tallies the ODE _near_callback kept.

        tableSum counts contacts with the plate that are not the carried
        object; glasSum counts how many contacts hold the object against the
        left press pads. The name matching is the original's, only the source
        of the contacts differs.
        """
        self.tableSum = 0
        self.glasSum = 0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first = self._geomName(contact.geom1)
            second = self._geomName(contact.geom2)
            for one, other in ((first, second), (second, first)):
                if one == 'plate' and other[:-2] != 'objectP':
                    self.tableSum += 1
                if other[:-2] == 'objectP' and one[:-1] == 'pressLeft':
                    self.glasSum += 1

    def step(self):
        MuJoCoEnvironment.step(self)
        self._countContacts()

    def reset(self):
        MuJoCoEnvironment.reset(self)
        self.pert = asarray([1.5, 0.0, 1.0])
        self._applyPerturbation()
        self.tableSum = 0
        self.glasSum = 0

    def _applyPerturbation(self):
        """Displace the objectP* bodies, as the ODE loadXODE override did."""
        import mujoco

        for bodyId in range(1, self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bodyId) or ''
            if name[:-2] != 'objectP':
                continue
            jointId = self.model.body_jntadr[bodyId]
            if jointId < 0 or self.model.jnt_type[jointId] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            address = self.model.jnt_qposadr[jointId]
            self.data.qpos[address:address + 3] += self.pert
        mujoco.mj_forward(self.model, self.data)
