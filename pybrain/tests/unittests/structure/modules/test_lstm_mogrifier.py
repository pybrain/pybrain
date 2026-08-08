"""
Tests for MogrifierLSTMLayer.

    >>> from pybrain.structure import MogrifierLSTMLayer

Unlike every other LSTM variant here, this layer takes the raw input rather
than pre-summed gate inputs, so indim is the input width and not four times the
cell count:

    >>> layer = MogrifierLSTMLayer(2, 3, rounds=4)
    >>> layer.indim, layer.outdim
    (2, 3)

It owns its weights accordingly. With no mogrifier rounds that is an input
matrix and a recurrent matrix, 4c by d and 4c by c:

    >>> MogrifierLSTMLayer(2, 3, rounds=0).paramdim      # 4*3*2 + 4*3*3
    60

Each round adds one more matrix of c by d:

    >>> [MogrifierLSTMLayer(2, 3, rounds=r).paramdim for r in range(5)]
    [60, 66, 72, 78, 84]

    >>> MogrifierLSTMLayer(2, 3, rounds=-1)
    Traceback (most recent call last):
        ...
    ValueError: rounds must not be negative


The rounds alternate
====================

Odd rounds scale the input by a gate read off the previous output; even rounds
scale the previous output by a gate read off the input. The gate sizes follow:

    >>> layer = MogrifierLSTMLayer(5, 2, rounds=4)
    >>> [len(layer.mogGate1[0]), len(layer.mogGate2[0]),
    ...  len(layer.mogGate3[0]), len(layer.mogGate4[0])]
    [5, 2, 5, 2]

At the first timestep the previous output is zero, so every odd gate sits at
sigmoid(0) = 0.5 and the factor of two makes the round the identity on the
input:

    >>> from numpy import array, allclose
    >>> layer = MogrifierLSTMLayer(3, 2, rounds=1)
    >>> raw = array([1.0, -2.0, 0.5])
    >>> _ = layer.activate(raw)
    >>> bool(allclose(layer.xfinal[0], raw))
    True

That is what the factor of two is for: the modulation starts at the identity
rather than halving the signal on every round.


Gradients
=========

The alternating rounds make this the most involved backward pass in the
library, so it is checked at several round counts. Zero rounds exercises the
plain cell underneath; four exercises the full chain.

    >>> from pybrain.tests.helpers import gradientCheck
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> import contextlib, io
    >>> from numpy import random
    >>> def build(rounds):
    ...     net = RecurrentNetwork()
    ...     hidden = MogrifierLSTMLayer(2, 3, rounds=rounds)
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     net.sortModules()
    ...     return net
    >>> def passes(rounds, seeds=6):
    ...     good = 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             good += bool(gradientCheck(build(rounds)))
    ...     return good
    >>> passes(0) >= 4
    True
    >>> passes(1) >= 4
    True
    >>> passes(2) >= 4
    True
    >>> passes(4) >= 4
    True

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
