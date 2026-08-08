"""
Tests for MultiCellLSTMLayer, blocks whose cells share one set of gates.

    >>> from pybrain.structure import LSTMLayer, MultiCellLSTMLayer

Three cells cost twelve inputs as single-cell blocks and six as one block,
because gating is paid for once instead of three times:

    >>> LSTMLayer(3).indim, LSTMLayer(3).outdim
    (12, 3)
    >>> MultiCellLSTMLayer(3, 1).indim, MultiCellLSTMLayer(3, 1).outdim
    (6, 3)

One cell per block reduces to LSTMLayer's shape exactly, which is what makes
the two comparable:

    >>> MultiCellLSTMLayer(1, 3).indim, MultiCellLSTMLayer(1, 3).outdim
    (12, 3)

Peepholes cost one weight per cell per gate:

    >>> MultiCellLSTMLayer(3, 2, peepholes=True).paramdim
    18
    >>> MultiCellLSTMLayer(3, 2).paramdim
    0

Degenerate sizes are refused rather than silently accepted:

    >>> MultiCellLSTMLayer(0)
    Traceback (most recent call last):
        ...
    ValueError: cells and blocks must both be at least 1


The gates really are shared
===========================

One gate governs every cell of its block. Closing the output gate of a
three-cell block silences all three cells at once, whatever their cell inputs
say. The input layout is: input gate, forget gate, the cell inputs, output
gate.

    >>> from numpy import array, zeros
    >>> shared = MultiCellLSTMLayer(3, 1)
    >>> closed = array([5.0, 0.0, 1.0, 2.0, 3.0, -20.0])   # output gate shut
    >>> bool((abs(shared.activate(closed)) < 1e-6).all())
    True

Opening it lets all three through, with the cells differing only by their own
inputs:

    >>> shared.reset()
    >>> open_ = array([5.0, 0.0, 1.0, 2.0, 3.0, 20.0])     # output gate open
    >>> out = shared.activate(open_)
    >>> bool((abs(out) > 1e-3).all()), bool(out[0] < out[1] < out[2])
    (True, True)

Three single-cell blocks cannot do that with one value, because each has its
own output gate to set -- twelve inputs rather than six, and shutting one cell
leaves the others untouched:

    >>> separate = LSTMLayer(3)
    >>> shut = array([5.0, 5.0, 5.0,  0.0, 0.0, 0.0,  1.0, 2.0, 3.0,  -20.0, 20.0, 20.0])
    >>> out = separate.activate(shut)
    >>> bool(abs(out[0]) < 1e-6), bool((abs(out[1:]) > 1e-3).all())
    (True, True)


Gradients
=========

The hand-derived backward pass is checked against numerical gradients, at
several block and cell counts, with and without peepholes. gradientCheck works
on random data and occasionally trips its own tolerance, so each configuration
is given several seeds and has to succeed on most of them -- the same standard
LSTMLayer meets.

    >>> from pybrain.tests.helpers import gradientCheck
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> import contextlib, io
    >>> def build(cells, blocks, peepholes):
    ...     net = RecurrentNetwork()
    ...     hidden = MultiCellLSTMLayer(cells, blocks, peepholes=peepholes)
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     net.addRecurrentConnection(FullConnection(hidden, hidden))
    ...     net.sortModules()
    ...     return net
    >>> from numpy import random
    >>> def passes(cells, blocks, peepholes, seeds=6):
    ...     good = 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             good += bool(gradientCheck(build(cells, blocks, peepholes)))
    ...     return good
    >>> passes(1, 1, False) >= 5
    True
    >>> passes(3, 1, False) >= 5
    True
    >>> passes(2, 3, False) >= 5
    True
    >>> passes(3, 1, True) >= 5
    True


buildNetwork honours recurrent=False
====================================

A sequential hidden class forces the network type to be recurrent, but that
should not by itself wire the hidden layer back into itself. Asking for
recurrent=False leaves that connection out:

    >>> from pybrain.tools.shortcuts import buildNetwork
    >>> len(buildNetwork(2, 3, 1, hiddenclass=LSTMLayer, recurrent=True).recurrentConns)
    1
    >>> len(buildNetwork(2, 3, 1, hiddenclass=LSTMLayer, recurrent=False).recurrentConns)
    0

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
