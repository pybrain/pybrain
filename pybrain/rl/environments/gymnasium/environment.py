"""Run PyBrain learners on Gymnasium environments.

This is what pybrain.tools.rlgluebridge was for: connecting PyBrain agents to
environments maintained elsewhere. RL-Glue, the protocol it spoke, has had no
maintained implementations for over a decade, so the bridge led nowhere.
`Gymnasium <https://gymnasium.farama.org/>`_ is where that ecosystem went.

Two shapes have to be reconciled. Gymnasium's step returns five values --
observation, reward, terminated, truncated, info -- where PyBrain splits the
same information between an Environment, which only observes and acts, and a
Task, which judges reward and decides when an episode ends. The environment
here keeps what the task needs; :class:`GymnasiumTask` reads it back.
"""
__author__ = 'Marcus Grum'

import warnings

from numpy import asarray, clip, ravel

from pybrain.rl.environments.environment import Environment


def _requireGymnasium():
    try:
        import gymnasium
    except ImportError:
        raise ImportError(
            "This environment needs the gymnasium package installed "
            "(pip install gymnasium).")
    return gymnasium


class GymnasiumEnvironment(Environment):
    """A Gymnasium environment presented as a PyBrain one.

    >>> from pybrain.rl.environments.gymnasium import GymnasiumEnvironment
    >>> env = GymnasiumEnvironment('CartPole-v1', seed=0)
    >>> env.indim, env.outdim
    (2, 4)
    """

    def __init__(self, envId, render=False, seed=None, **kwargs):
        """
        :arg envId: the Gymnasium id, e.g. ``'CartPole-v1'``
        :key render: open Gymnasium's own window
        :key seed: seed passed to the environment on every reset, for
            reproducibility
        :key others: passed through to ``gymnasium.make``
        """
        gymnasium = _requireGymnasium()
        self.envId = envId
        self.seed = seed
        self.env = gymnasium.make(
            envId, render_mode='human' if render else None, **kwargs)

        self._discrete = isinstance(self.env.action_space,
                                    gymnasium.spaces.Discrete)
        self.lastReward = 0.0
        self.terminated = False
        self.truncated = False
        self.stepCounter = 0
        self.reset()

    # ------------------------------------------------------------ dimensions

    @property
    def indim(self):
        """Action width.

        For a discrete space this is the number of actions, so a controller can
        emit one value per action and the largest wins -- the arrangement
        PyBrain's ActionValueNetwork already produces. For a continuous space
        it is the action vector's own width.
        """
        if self._discrete:
            return int(self.env.action_space.n)
        return int(asarray(self.env.action_space.shape).prod())

    @property
    def outdim(self):
        return len(self.getSensors())

    # --------------------------------------------------------------- running

    def reset(self):
        """Start a new episode."""
        observation, _info = self.env.reset(seed=self.seed)
        self._observation = ravel(asarray(observation, dtype=float))
        self.lastReward = 0.0
        self.terminated = False
        self.truncated = False
        self.stepCounter = 0

    def getSensors(self):
        return [float(v) for v in self._observation]

    def performAction(self, action):
        """Translate the action, step, and keep what the task will ask for."""
        if self.terminated or self.truncated:
            warnings.warn("stepping a finished episode; call reset() first")
        observation, reward, terminated, truncated, _info = self.env.step(
            self._toGymAction(action))
        self._observation = ravel(asarray(observation, dtype=float))
        self.lastReward = float(reward)
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)
        self.stepCounter += 1

    def _toGymAction(self, action):
        """PyBrain hands out float vectors; Gymnasium wants its own space."""
        values = ravel(asarray(action, dtype=float))
        if self._discrete:
            # one value per action: the largest wins. A single value is taken
            # as an index, which is what a table-based learner emits.
            index = int(values.argmax()) if values.size > 1 else int(round(values[0]))
            return int(clip(index, 0, self.env.action_space.n - 1))
        space = self.env.action_space
        return clip(values, space.low, space.high).astype(space.dtype).reshape(space.shape)

    def close(self):
        self.env.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
