"""
Tests for LayerNormLSTMLayer.

    >>> from pybrain.structure import LayerNormLSTMLayer, LSTMLayer

Same wiring as LSTMLayer -- four inputs per cell -- but ten parameters per
cell, a gain and a bias for each of the five normalised vectors:

    >>> LayerNormLSTMLayer(3).indim, LayerNormLSTMLayer(3).outdim
    (12, 3)
    >>> LayerNormLSTMLayer(3).paramdim
    30
    >>> LSTMLayer(3).paramdim
    0

    >>> LayerNormLSTMLayer(0)
    Traceback (most recent call last):
        ...
    ValueError: dim must be at least 1


Normalisation is across the units
=================================

That is the whole idea, and it has a consequence worth knowing: with a single
cell there is nothing to normalise across. The centred vector is zero, so the
normalised vector is zero whatever the input, and only the bias survives.

    >>> from numpy import array
    >>> one = LayerNormLSTMLayer(1)
    >>> _ = one.activate(array([5.0, 1.0, 2.0, -3.0]))
    >>> [round(float(one.ingateHat[0][0]), 6), round(float(one.outgateHat[0][0]), 6)]
    [0.0, 0.0]

With several cells the normalised gate vector has zero mean and unit scale by
construction:

    >>> layer = LayerNormLSTMLayer(4)
    >>> _ = layer.activate(array([1.0, 5.0, -2.0, 0.5,
    ...                           0.0, 0.0, 0.0, 0.0,
    ...                           1.0, 1.0, 1.0, 1.0,
    ...                           2.0, 0.0, -1.0, 3.0]))
    >>> hat = layer.ingateHat[0]
    >>> abs(round(float(hat.mean()), 6)), round(float((hat ** 2).mean()), 4)
    (0.0, 1.0)

The scale is a hair under one because of the epsilon guarding the division,
which is why that check is to four places and not to six.


Gradients
=========

The normalisation has its own backward pass, coupling every unit of a vector to
every other, so this is the check that matters most here.

    >>> from pybrain.tests.helpers import gradientCheck
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> import contextlib, io
    >>> from numpy import random
    >>> def build(dim):
    ...     net = RecurrentNetwork()
    ...     hidden = LayerNormLSTMLayer(dim)
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     net.addRecurrentConnection(FullConnection(hidden, hidden))
    ...     net.sortModules()
    ...     return net
    >>> def passes(dim, seeds=6):
    ...     good = 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             good += bool(gradientCheck(build(dim)))
    ...     return good
    >>> passes(1) >= 5
    True
    >>> passes(3) >= 5
    True
    >>> passes(5) >= 5
    True


buildNetwork accepts it
=======================

    >>> from pybrain.tools.shortcuts import buildNetwork
    >>> buildNetwork(2, 4, 1, hiddenclass=LayerNormLSTMLayer).activate([1.0, 2.0]).shape
    (1,)

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
