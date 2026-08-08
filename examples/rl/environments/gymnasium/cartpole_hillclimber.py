#!/usr/bin/env python3
""" Learn to balance Gymnasium's CartPole with a PyBrain optimiser.

Run it from the repository root::

    python -m examples.rl.environments.gymnasium.cartpole_hillclimber

Needs gymnasium::

    pip install -e ".[gymnasium]"
"""
__author__ = 'Marcus Grum'

import numpy

from pybrain.optimization import HillClimber
from pybrain.rl.agents import OptimizationAgent
from pybrain.rl.environments.gymnasium import GymnasiumEnvironment, GymnasiumTask
from pybrain.rl.experiments import EpisodicExperiment
from pybrain.tools.shortcuts import buildNetwork

numpy.random.seed(3)

# any Gymnasium id works here; CartPole is the shortest to watch learn
environment = GymnasiumEnvironment('CartPole-v1', seed=0)
task = GymnasiumTask(environment)

# the controller maps the four observations onto one value per action;
# the largest wins
controller = buildNetwork(task.outdim, 4, task.indim, bias=True)
controller._setParameters(numpy.zeros(len(controller.params)))

agent = OptimizationAgent(controller, HillClimber(storeAllEvaluations=True))
experiment = EpisodicExperiment(task, agent)

for episode in range(60):
    experiment.doEpisodes(1)
    rewards = agent.learner._allEvaluations
    if episode % 10 == 0:
        print("episode %3d   best so far: %5.0f steps"
              % (episode, max(float(r) for r in rewards)))

rewards = [float(r) for r in agent.learner._allEvaluations]
print("\nstarted at %.0f steps, best %.0f" % (rewards[0], max(rewards)))

# pass render=True to watch it, once it has learnt something:
##   GymnasiumEnvironment('CartPole-v1', render=True)
