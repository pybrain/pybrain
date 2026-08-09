"""A physics environment backed by MuJoCo, replacing ODEEnvironment.

The pybrain-facing surface is deliberately the same as the ODE version's, so
the instances and tasks that were written against it keep working: loadXODE,
reset, step, performAction, addSensor, addActuator, getSensors, indim/outdim.

What changes is underneath. ODE was an imperative object graph that the old
code mutated joint by joint; MuJoCo compiles a scene once into an MjModel and
then advances an MjData. Collision handling, contact joints and the passpairs
bookkeeping all disappear into that compilation -- see xodeconvert.
"""
__author__ = 'Thomas Rueckstiess, ruecksti@in.tum.de and Marcus Grum'

import warnings

from numpy import asarray

from pybrain.rl.environments.environment import Environment
from pybrain.rl.environments.mujoco.xodeconvert import convertFile


def _requireMuJoCo():
    """Import mujoco, or explain what is missing.

    The converter alone needs no engine, so the import stays out of module
    scope: xodeconvert remains usable wherever mujoco has no wheel -- macOS on
    Intel, for one.
    """
    try:
        import mujoco
    except ImportError:
        raise ImportError(
            "This environment needs the mujoco package installed "
            "(pip install mujoco). Note that MuJoCo ships no wheel for "
            "Intel macOS; Linux and Apple Silicon are fine.")
    return mujoco


class MuJoCoEnvironment(Environment):
    """Rigid body simulation for scenes described in XODE files."""

    # kept for compatibility; MuJoCo takes the exclusions at compile time
    passpairs = []
    verbosity = 0

    def __init__(self, render=False, realtime=False, **kwargs):
        self.render = render
        self.realtime = realtime
        self._viewer = None

        self.sensors = []
        self.actuators = []
        self.excludesensors = []

        self.dt = 0.01
        self.stepsPerAction = 1
        self.stepCounter = 0

        self.model = None
        self.data = None
        self._info = None
        self._currentXODEfile = None

    # ------------------------------------------------------------------ setup

    def loadXODE(self, filename, reload=False):
        """Compile a XODE scene file into the simulation."""
        mujoco = _requireMuJoCo()

        self._currentXODEfile = filename
        mjcf, info = convertFile(filename, timestep=self.dt)
        self._info = info
        self.model = mujoco.MjModel.from_xml_string(mjcf)
        self.data = mujoco.MjData(self.model)
        self._initialQpos = self.data.qpos.copy()

        if info['unsupportedLoops'] and self.verbosity > 0:
            warnings.warn("closed kinematic chains dropped: %s"
                          % ', '.join(info['unsupportedLoops']))

        self.passpairs = [eval(g) for g in info['config'].get('passpairs', [])]  # noqa: S307

        # sensors added before the scene existed still need wiring up
        for sensor in self.sensors:
            sensor._connect(self)
        for actuator in self.actuators:
            actuator._connect(self)

        if self.render:
            self._openViewer()

    def reset(self):
        """Return the scene to the state it was compiled in."""
        import mujoco

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._initialQpos
        mujoco.mj_forward(self.model, self.data)
        self.stepCounter = 0
        for sensor in self.sensors:
            sensor._update()

    def setGravity(self, g):
        """Set gravity along negative y, the convention the XODE scenes use."""
        self.model.opt.gravity[:] = (0.0, -g, 0.0)

    # -------------------------------------------------------------- accessors

    def addSensor(self, sensor):
        from pybrain.rl.environments.mujoco.sensors import Sensor
        if not isinstance(sensor, Sensor):
            raise TypeError("the given sensor is not an instance of Sensor")
        self.sensors.append(sensor)
        if self.model is not None:
            sensor._connect(self)

    def addActuator(self, actuator):
        from pybrain.rl.environments.mujoco.actuators import Actuator
        if not isinstance(actuator, Actuator):
            raise TypeError("the given actuator is not an instance of Actuator")
        self.actuators.append(actuator)
        if self.model is not None:
            actuator._connect(self)

    def getSensors(self):
        """Flat list of every sensor's values, minus the excluded ones."""
        output = []
        for sensor in self.sensors:
            if sensor.name not in self.excludesensors:
                output.extend(sensor.getValues())
        return output

    def excludeSensors(self, exclist):
        self.excludesensors.extend(exclist)

    def getSensorNames(self):
        return [s.name for s in self.sensors]

    def getActuatorNames(self):
        return [a.name for a in self.actuators]

    def getSensorByName(self, name):
        for sensor in self.sensors:
            if sensor.name == name:
                return sensor.getValues()
        warnings.warn("sensor %r not found" % name)
        return []

    @property
    def indim(self):
        return sum(a.getNumValues() for a in self.actuators)

    def getActionLength(self):
        return self.indim

    @property
    def outdim(self):
        return len(self.getSensors())

    def getCurrentStep(self):
        return self.stepCounter

    # ------------------------------------------------------------- simulation

    def performAction(self, action):
        """Hand the action to the actuators and advance the simulation."""
        action = asarray(action, dtype=float).ravel()
        offset = 0
        for actuator in self.actuators:
            count = actuator.getNumValues()
            actuator._update(action[offset:offset + count])
            offset += count
        for _ in range(self.stepsPerAction):
            self.step()

    def step(self):
        """Advance by one timestep and refresh the sensors."""
        import mujoco

        mujoco.mj_step(self.model, self.data)
        self.stepCounter += 1
        for sensor in self.sensors:
            sensor._update()
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    # ----------------------------------------------------------------- viewer

    def _openViewer(self):
        """MuJoCo's own viewer replaces the ODE version's UDP/OpenGL process."""
        try:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        except Exception as error:
            warnings.warn("could not open the MuJoCo viewer: %s" % error)
            self._viewer = None

    def closeViewer(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
