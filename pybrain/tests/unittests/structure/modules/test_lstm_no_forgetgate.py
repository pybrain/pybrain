"""
Tests for LSTMLayer(dim, forgetgate=False), the cell as published in 1997.

    >>> from pybrain.structure import LSTMLayer

Without a forget gate the layer takes three inputs per cell rather than four,
in the order input gate, cell input, output gate:

    >>> LSTMLayer(4).indim, LSTMLayer(4, forgetgate=False).indim
    (16, 12)

Peepholes drop from three weights per cell to two, since a gate that does not
exist needs no view of the state:

    >>> LSTMLayer(4, peepholes=True).paramdim
    12
    >>> LSTMLayer(4, peepholes=True, forgetgate=False).paramdim
    8

The setting is recorded for serialisation under its constructor name:

    >>> LSTMLayer(2, forgetgate=False).argdict['forgetgate']
    False


The state is a pure accumulator
===============================

With a forget gate the state decays by whatever the gate says. Without one it
does not decay at all: what is written stays, and further writes add to it.

    >>> from numpy import array
    >>> layer = LSTMLayer(1, forgetgate=False)
    >>> layer._growBuffers(); layer._growBuffers()
    >>> def step(values):
    ...     out = layer.activate(array(values))
    ...     layer.offset += 1
    ...     return out

Write once with the input gate open:

    >>> _ = step([20.0, 3.0, 20.0])
    >>> round(float(layer.state[0][0]), 3)
    0.995

Now shut the input gate. Nothing is added, and nothing is lost either -- there
is no gate that could remove it:

    >>> _ = step([-20.0, 3.0, 20.0])
    >>> round(float(layer.state[1][0]), 3)
    0.995

Open it again and the new value is added on top rather than replacing:

    >>> _ = step([20.0, 3.0, 20.0])
    >>> round(float(layer.state[2][0]), 3)
    1.99

That unbounded growth is the reason Gers, Schmidhuber and Cummins added the
forget gate in 2000: on a continual stream the state eventually saturates the
output squashing function and stops carrying information.

    >>> from numpy import tanh
    >>> round(float(tanh(1.99)), 3)
    0.963


Gradients
=========

    >>> from pybrain.tests.helpers import gradientCheck
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> import contextlib, io
    >>> from numpy import random
    >>> def build(dim, peepholes):
    ...     net = RecurrentNetwork()
    ...     hidden = LSTMLayer(dim, peepholes=peepholes, forgetgate=False)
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
    >>> passes(3, False) >= 5
    True
    >>> passes(3, True) >= 5
    True


The default is unchanged
========================

Everything above is opt-in; leaving the keyword alone gives the layer exactly
as it was.

    >>> LSTMLayer(3).indim, LSTMLayer(3).hasForgetGate
    (12, True)

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
