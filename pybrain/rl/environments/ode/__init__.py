__author__ = 'Marcus Grum'
try:
    import ode, xode.parser, xode.body, xode.geom #@Reimport
except ImportError:
    raise ImportError(
        'This environment requires py-ode (last released 2012) and xode, '
        'which is no longer distributed at all. Use '
        'pybrain.rl.environments.mujoco instead: it runs the same scene '
        'files on MuJoCo, with the same environment, sensor and actuator '
        'classes. The .xode models in this package are still its input.')

from pybrain.rl.environments.ode.environment import ODEEnvironment
from pybrain.rl.environments.ode.sensors import *
from pybrain.rl.environments.ode.actuators import *
from pybrain.rl.environments.ode.instances import *