"""Actuators driving a MuJoCo simulation.

Same class names and semantics as the ODE version. Torques are written to
data.ctrl; xodeconvert emits one <motor> per controllable joint, carrying the
force limit from the XODE axis's FMax.

One asymmetry from the original is kept deliberately: a slider joint reports a
value through JointSensor but consumes none of the action vector, because the
ODE code counted it as zero ("slider joints are currently only used for touch
sensors"). Changing that would shift every action index behind it.
"""
__author__ = 'Thomas Rueckstiess, ruecksti@in.tum.de and Marcus Grum'

import warnings

from pybrain.utilities import Named


def _motorsForJoints(model, names=None):
    """Ids of the motors acting on hinge joints, in model order.

    Returns (motorIds, jointNames) so callers can report what they drive.
    """
    import mujoco

    motors, driven = [], []
    for actuatorId in range(model.nu):
        jointId = model.actuator_trnid[actuatorId, 0]
        if model.jnt_type[jointId] != mujoco.mjtJoint.mjJNT_HINGE:
            continue                                    # sliders take no action
        jointName = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jointId)
        if names is not None and jointName not in names:
            continue
        motors.append(actuatorId)
        driven.append(jointName)

    if names is not None:
        missing = [n for n in names if n not in driven]
        for name in missing:
            warnings.warn("joint %r has no motor to drive" % name)
    return motors, driven


class Actuator(Named):
    """Base class. An actuator consumes numValues entries of the action."""

    def __init__(self, name, numValues):
        self._numValues = numValues
        self.name = name
        self._world = None

    def _update(self, action):
        pass

    def _connect(self, world):
        self._world = world

    def setNumValues(self, numValues):
        self._numValues = numValues

    def getNumValues(self):
        return self._numValues


class JointActuator(Actuator):
    """Applies one torque per controllable joint."""

    def __init__(self, name='JointActuator'):
        Actuator.__init__(self, name, 0)
        self._motors = []

    def _selectMotors(self):
        return _motorsForJoints(self._world.model)

    def _connect(self, world):
        Actuator._connect(self, world)
        self._motors, self._driven = self._selectMotors()
        self._numValues = len(self._motors)

    def _update(self, action):
        assert len(action) == self._numValues, \
            "expected %d values, got %d" % (self._numValues, len(action))
        ctrl = self._world.data.ctrl
        for motor, value in zip(self._motors, action):
            ctrl[motor] = value


class SpecificJointActuator(JointActuator):
    """Applies a torque to the named joints only."""

    def __init__(self, jointNames, name=None):
        JointActuator.__init__(self, name or 'SpecificJointActuator')
        self._names = jointNames

    def _selectMotors(self):
        return _motorsForJoints(self._world.model, self._names)


class CopyJointActuator(JointActuator):
    """Drives every named joint from a single action value."""

    def __init__(self, jointNames, name=None):
        JointActuator.__init__(self, name or 'CopyJointActuator')
        self._names = jointNames

    def _selectMotors(self):
        return _motorsForJoints(self._world.model, self._names)

    def _connect(self, world):
        Actuator._connect(self, world)
        self._motors, self._driven = self._selectMotors()
        self._numValues = 1

    def _update(self, action):
        assert len(action) == 1, "expected 1 value, got %d" % len(action)
        ctrl = self._world.data.ctrl
        for motor in self._motors:
            ctrl[motor] = action[0]
