"""The task half of the Gymnasium bridge."""
__author__ = 'Marcus Grum'

from numpy import isfinite

from pybrain.rl.environments.episodic import EpisodicTask


class GymnasiumTask(EpisodicTask):
    """Reads reward and episode end back out of a :class:`GymnasiumEnvironment`.

    Gymnasium distinguishes `terminated` -- the episode reached a terminal
    state -- from `truncated`, a time limit cutting it short. PyBrain has one
    notion of finished, so both end the episode; :attr:`terminated` and
    :attr:`truncated` on the environment keep the distinction for anyone who
    needs it.
    """

    def __init__(self, environment, normalise=True):
        EpisodicTask.__init__(self, environment)
        if normalise:
            self.sensor_limits = self._observationLimits()

    def _observationLimits(self):
        """Bounds for scaling observations to (-1, 1), where they are finite.

        Several Gymnasium spaces are unbounded in some components -- CartPole's
        pole velocity, for one. `None` leaves those untouched, which is what
        Task.normalize expects.
        """
        space = self.env.env.observation_space
        low, high = getattr(space, 'low', None), getattr(space, 'high', None)
        if low is None or high is None:
            return None
        return [(float(lo), float(hi)) if isfinite(lo) and isfinite(hi) else None
                for lo, hi in zip(low.ravel(), high.ravel())]

    def getReward(self):
        return self.env.lastReward

    def isFinished(self):
        return self.env.terminated or self.env.truncated
