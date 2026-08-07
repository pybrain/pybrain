"""Physics environments backed by MuJoCo.

Replaces pybrain.rl.environments.ode, which depended on two packages that no
longer exist: the ODE engine (py-ode, last released 2012) and the parser of its
scene format (xode, not distributed at all any more). The .xode scene files are
kept and translated on load -- see xodeconvert.
"""
__author__ = 'Thomas Rueckstiess, ruecksti@in.tum.de and Marcus Grum'

from pybrain.rl.environments.mujoco.xodeconvert import (
    convert, convertFile, ConversionError)
from pybrain.rl.environments.mujoco.environment import MuJoCoEnvironment
from pybrain.rl.environments.mujoco import sensors, actuators
