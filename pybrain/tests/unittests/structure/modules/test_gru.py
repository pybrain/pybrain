"""
Tests for GRULayer.

    >>> from pybrain.structure import GRULayer, LSTMLayer

Three inputs per unit against the four an LSTM cell needs, because there is no
separate cell state and therefore no output gate:

    >>> GRULayer(4).indim, GRULayer(4).outdim
    (12, 4)
    >>> LSTMLayer(4).indim, LSTMLayer(4).outdim
    (16, 4)

The recurrent weights belong to the layer rather than to a connection, so
unlike LSTMLayer it carries parameters of its own -- three square matrices:

    >>> GRULayer(4).paramdim
    48
    >>> LSTMLayer(4).paramdim
    0

Degenerate sizes are refused:

    >>> GRULayer(0)
    Traceback (most recent call last):
        ...
    ValueError: dim must be at least 1


The update gate does what it says
=================================

Closing the update gate holds the previous output unchanged, whatever the
candidate input says. The input layout is: reset gate, update gate, candidate.

A layer driven by hand has to be told when a timestep ends -- inside a network
that is the network's job, and ``activate`` on its own keeps overwriting
timestep zero:

    >>> from numpy import array
    >>> layer = GRULayer(2)
    >>> layer.params[:] = 0.0        # no recurrent contribution, to isolate the gate
    >>> layer._growBuffers()         # room for the second and third timestep
    >>> layer._growBuffers()
    >>> def step(values):
    ...     out = layer.activate(array(values))
    ...     layer.offset += 1
    ...     return out

Update gate wide open: the candidate passes straight through.

    >>> first = step([0.0, 0.0,  20.0, 20.0,  1.0, -1.0])
    >>> bool(first[0] > 0.7), bool(first[1] < -0.7)
    (True, True)

Update gate shut: the previous output survives intact, and the candidate input
is ignored however large it is.

    >>> second = step([0.0, 0.0,  -20.0, -20.0,  5.0, 5.0])
    >>> bool(abs(second - first).max() < 1e-6)
    True

Open again: the candidate takes over.

    >>> third = step([0.0, 0.0,  20.0, 20.0,  5.0, 5.0])
    >>> bool((third > 0.9).all())
    True


Gradients
=========

The layer is self-recurrent, so it is checked both on its own and with a
recurrent connection added on top. gradientCheck works on random data and
trips its own tolerance now and then, so each configuration gets several seeds
and has to pass most -- the same standard LSTMLayer meets.

    >>> from pybrain.tests.helpers import gradientCheck
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> import contextlib, io
    >>> from numpy import random
    >>> def build(dim, recurrent):
    ...     net = RecurrentNetwork()
    ...     hidden = GRULayer(dim)
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     if recurrent:
    ...         net.addRecurrentConnection(FullConnection(hidden, hidden))
    ...     net.sortModules()
    ...     return net
    >>> def passes(dim, recurrent, seeds=6):
    ...     good = 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             good += bool(gradientCheck(build(dim, recurrent)))
    ...     return good
    >>> passes(1, False) >= 5
    True
    >>> passes(3, False) >= 5
    True
    >>> passes(3, True) >= 5
    True


buildNetwork accepts it
=======================

    >>> from pybrain.tools.shortcuts import buildNetwork
    >>> net = buildNetwork(2, 3, 1, hiddenclass=GRULayer)
    >>> net.activate([1.0, 2.0]).shape
    (1,)

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
