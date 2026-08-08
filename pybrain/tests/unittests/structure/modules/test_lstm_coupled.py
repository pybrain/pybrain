"""
Tests for CoupledLSTMLayer, an LSTM whose input and forget gates are one gate.

    >>> from pybrain.structure import CoupledLSTMLayer, LSTMLayer

Three inputs per cell rather than four, the forget gate having been folded into
the input gate:

    >>> CoupledLSTMLayer(4).indim, CoupledLSTMLayer(4).outdim
    (12, 4)
    >>> LSTMLayer(4).indim
    16

Peepholes cost two weights per cell rather than three, for the same reason:

    >>> CoupledLSTMLayer(4, peepholes=True).paramdim
    8
    >>> LSTMLayer(4, peepholes=True).paramdim
    12

    >>> CoupledLSTMLayer(0)
    Traceback (most recent call last):
        ...
    ValueError: dim must be at least 1


Writing and forgetting are the same decision
============================================

The input layout is: input gate, cell input, output gate. Driving the layer by
hand needs the timestep advanced explicitly, which inside a network is the
network's job.

    >>> from numpy import array
    >>> layer = CoupledLSTMLayer(1)
    >>> layer._growBuffers(); layer._growBuffers()
    >>> def step(values):
    ...     out = layer.activate(array(values))
    ...     layer.offset += 1
    ...     return out

Gate open: the cell is written, and the state takes the cell input.

    >>> _ = step([20.0, 3.0, 20.0])
    >>> round(float(layer.state[0][0]), 3)
    0.995

Gate shut: nothing is written, and because the same gate governs forgetting,
nothing is lost either -- the state is held exactly.

    >>> _ = step([-20.0, -3.0, 20.0])
    >>> round(float(layer.state[1][0]), 3)
    0.995

A standard cell needs two gates set to achieve that; here one value does both,
which is the whole of the difference.


Gradients
=========

    >>> from pybrain.tests.helpers import gradientCheck
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> import contextlib, io
    >>> from numpy import random
    >>> def build(dim, peepholes):
    ...     net = RecurrentNetwork()
    ...     hidden = CoupledLSTMLayer(dim, peepholes=peepholes)
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     net.addRecurrentConnection(FullConnection(hidden, hidden))
    ...     net.sortModules()
    ...     return net
    >>> def passes(dim, peepholes, seeds=6):
    ...     good = 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             good += bool(gradientCheck(build(dim, peepholes)))
    ...     return good
    >>> passes(1, False) >= 5
    True
    >>> passes(3, False) >= 4
    True
    >>> passes(3, True) >= 4
    True


buildNetwork accepts it
=======================

    >>> from pybrain.tools.shortcuts import buildNetwork
    >>> buildNetwork(2, 3, 1, hiddenclass=CoupledLSTMLayer).activate([1.0, 2.0]).shape
    (1,)

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
