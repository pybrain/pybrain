"""
Tests for ProjectedLSTMLayer.

    >>> from pybrain.structure import ProjectedLSTMLayer, LSTMLayer

Input and output size come apart: 4c inputs for c cells, but only r outputs.

    >>> layer = ProjectedLSTMLayer(6, 2)
    >>> layer.indim, layer.outdim
    (24, 2)
    >>> LSTMLayer(6).indim, LSTMLayer(6).outdim
    (24, 6)

The projection matrix is the layer's own parameter, r by c:

    >>> layer.paramdim
    12
    >>> ProjectedLSTMLayer(6, 2, peepholes=True).paramdim
    30

    >>> ProjectedLSTMLayer(4, 0)
    Traceback (most recent call last):
        ...
    ValueError: cells and projection must both be at least 1


What the projection saves
=========================

The saving is in the recurrent connection, which is the matrix that grows
quadratically. Six cells fed back directly need a 24 by 6 matrix; projected to
two, a 24 by 2 one.

    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> def recurrentSize(hidden):
    ...     net = RecurrentNetwork()
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     back = FullConnection(hidden, hidden)
    ...     net.addRecurrentConnection(back)
    ...     net.sortModules()
    ...     return back.paramdim
    >>> recurrentSize(LSTMLayer(6))
    144
    >>> recurrentSize(ProjectedLSTMLayer(6, 2))
    48

Same six cells of memory, a third of the recurrent weights.


Gradients
=========

    >>> from pybrain.tests.helpers import gradientCheck
    >>> import contextlib, io
    >>> from numpy import random
    >>> def build(cells, projection, peepholes):
    ...     net = RecurrentNetwork()
    ...     hidden = ProjectedLSTMLayer(cells, projection, peepholes=peepholes)
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     net.addRecurrentConnection(FullConnection(hidden, hidden))
    ...     net.sortModules()
    ...     return net
    >>> def passes(cells, projection, peepholes=False, seeds=6):
    ...     good = 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             good += bool(gradientCheck(build(cells, projection, peepholes)))
    ...     return good
    >>> passes(2, 1) >= 5
    True
    >>> passes(4, 2) >= 5
    True
    >>> passes(4, 2, peepholes=True) >= 4
    True


A projection to the cell count is not the identity
==================================================

Worth stating, because it is an easy assumption: with r = c the layer still
has a learnt matrix in the path, initialised at random like any other, so it
does not reduce to LSTMLayer.

    >>> ProjectedLSTMLayer(3, 3).paramdim
    9

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
