"""Sensors reading a MuJoCo simulation.

Same class names and semantics as the ODE version, because the instances and
tasks construct them by name. The implementations shrink considerably: where
the ODE code walked the XODE tree and switched on the joint class to flatten
degrees of freedom into a vector, MuJoCo already stores exactly that layout in
qpos and qvel.
"""
__author__ = 'Thomas Rueckstiess, ruecksti@in.tum.de and Marcus Grum'

import warnings

from numpy.linalg import norm

from pybrain.utilities import Named


class SizeError(Exception):
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return 'size not correct: %r' % (self.value,)


def _jointIds(model, names=None):
    """Ids of the single-degree-of-freedom joints, in model order.

    Free and ball joints are skipped: the ODE code could not read them either
    ("ball joints can't be controlled yet") and they do not map onto one value.
    """
    import mujoco

    if names is not None:
        ids = []
        for name in names:
            jointId = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jointId < 0:
                warnings.warn("joint %r not found" % name)
                continue
            ids.append(jointId)
        return ids
    return [j for j in range(model.njnt)
            if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE,
                                     mujoco.mjtJoint.mjJNT_SLIDE)]


def _bodyIds(model, names=None):
    import mujoco

    if names is not None:
        ids = []
        for name in names:
            bodyId = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bodyId < 0:
                warnings.warn("body %r not found" % name)
                continue
            ids.append(bodyId)
        return ids
    return list(range(1, model.nbody))          # 0 is the world body


class Sensor(Named):
    """Base class. A sensor has a name and a flat list of numValues values."""

    def __init__(self, name, numValues):
        self._numValues = numValues
        self.name = name
        self._values = [0] * self._numValues
        self._world = None

    def _update(self):
        pass

    def _connect(self, world):
        self._world = world

    def setNumValues(self, numValues):
        self._numValues = numValues

    def getNumValues(self):
        return self._numValues

    def setValues(self, values):
        if len(values) != self._numValues:
            raise SizeError(self._numValues)
        self._values = list(values)

    def getValues(self):
        return self._values


class JointSensor(Sensor):
    """Angle of every single-degree-of-freedom joint, as a flat list."""

    def __init__(self, name='JointSensor'):
        Sensor.__init__(self, name, 0)
        self._joints = []

    def _selectJoints(self):
        return _jointIds(self._world.model)

    def _connect(self, world):
        Sensor._connect(self, world)
        self._joints = self._selectJoints()
        self._addresses = [world.model.jnt_qposadr[j] for j in self._joints]
        self._update()
        self._numValues = len(self._values)

    def _update(self):
        qpos = self._world.data.qpos
        self._values = [float(qpos[a]) for a in self._addresses]

    def getJoints(self):
        return self._joints


class JointVelocitySensor(JointSensor):
    """Angular velocity of every single-degree-of-freedom joint."""

    def __init__(self, name='JointVelocitySensor'):
        JointSensor.__init__(self, name)

    def _connect(self, world):
        Sensor._connect(self, world)
        self._joints = self._selectJoints()
        self._addresses = [world.model.jnt_dofadr[j] for j in self._joints]
        self._update()
        self._numValues = len(self._values)

    def _update(self):
        qvel = self._world.data.qvel
        self._values = [float(qvel[a]) for a in self._addresses]


class SpecificJointSensor(JointSensor):
    """Angles of the named joints only."""

    def __init__(self, jointNames, name=None):
        JointSensor.__init__(self, name or 'SpecificJointSensor')
        self._names = jointNames

    def _selectJoints(self):
        return _jointIds(self._world.model, self._names)


class SpecificJointVelocitySensor(JointVelocitySensor):
    """Velocities of the named joints only."""

    def __init__(self, jointNames, name=None):
        JointVelocitySensor.__init__(self, name or 'SpecificJointVelocitySensor')
        self._names = jointNames

    def _selectJoints(self):
        return _jointIds(self._world.model, self._names)


class BodyPositionSensor(Sensor):
    """x, y, z of every body, flattened."""

    def __init__(self, name='BodyPositionSensor'):
        Sensor.__init__(self, name, 0)
        self._bodies = []

    def _selectBodies(self):
        return _bodyIds(self._world.model)

    def _connect(self, world):
        Sensor._connect(self, world)
        self._bodies = self._selectBodies()
        self._update()
        self._numValues = len(self._values)

    def _update(self):
        xpos = self._world.data.xpos
        self._values = [float(v) for b in self._bodies for v in xpos[b]]

    def getBodies(self):
        return self._bodies


class SpecificBodyPositionSensor(BodyPositionSensor):
    """Positions of the named bodies only."""

    def __init__(self, bodyNames, name=None):
        BodyPositionSensor.__init__(self, name or 'SpecificBodyPositionSensor')
        self._names = bodyNames

    def _selectBodies(self):
        return _bodyIds(self._world.model, self._names)


class DistToPointSensor(Sensor):
    """Distance of one body to a fixed point, the origin by default."""

    def __init__(self, bodyName, name='DistToPointSensor', point=(0, 0, 0)):
        Sensor.__init__(self, name, 1)
        self._values = [0]
        self._bodyName = bodyName
        self._point = point

    def _connect(self, world):
        Sensor._connect(self, world)
        ids = _bodyIds(world.model, [self._bodyName])
        self._body = ids[0] if ids else None
        self._update()

    def _update(self):
        if self._body is None:
            self.setValues([0])
            return
        position = self._world.data.xpos[self._body]
        self.setValues([float(norm(position - self._point))])


class BodyDistanceSensor(Sensor):
    """Distance between two bodies."""

    def __init__(self, bodyName1, bodyName2, name='BodyDistanceSensor'):
        Sensor.__init__(self, name, 1)
        self._values = [0]
        self._bodyName1 = bodyName1
        self._bodyName2 = bodyName2

    def _connect(self, world):
        Sensor._connect(self, world)
        first = _bodyIds(world.model, [self._bodyName1])
        second = _bodyIds(world.model, [self._bodyName2])
        self._first = first[0] if first else None
        self._second = second[0] if second else None
        self._update()

    def _update(self):
        if self._first is None or self._second is None:
            self.setValues([0])
            return
        xpos = self._world.data.xpos
        self.setValues([float(norm(xpos[self._first] - xpos[self._second]))])
