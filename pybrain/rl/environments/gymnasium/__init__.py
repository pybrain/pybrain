"""A bridge from PyBrain to Gymnasium environments.

Replaces what pybrain.tools.rlgluebridge offered: running PyBrain learners on
environments maintained elsewhere. See :mod:`.environment` for how the two
models are reconciled.
"""
__author__ = 'Marcus Grum'

from pybrain.rl.environments.gymnasium.environment import GymnasiumEnvironment
from pybrain.rl.environments.gymnasium.task import GymnasiumTask
