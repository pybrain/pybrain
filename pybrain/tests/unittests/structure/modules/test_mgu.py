"""
Tests for MGULayer, the one-gate end of the family.

    >>> from pybrain.structure import MGULayer, GRULayer, LSTMLayer

Two inputs per unit, against a GRU's three and an LSTM cell's four:

    >>> MGULayer(4).indim, GRULayer(4).indim, LSTMLayer(4).indim
    (8, 12, 16)

Two recurrent matrices rather than a GRU's three:

    >>> MGULayer(4).paramdim, GRULayer(4).paramdim
    (32, 48)

    >>> MGULayer(0)
    Traceback (most recent call last):
        ...
    ValueError: dim must be at least 1


One gate doing two jobs
=======================

The gate interpolates between the old value and the candidate, and also masks
what the candidate is allowed to see. The input layout is: gate, candidate.

    >>> from numpy import array
    >>> layer = MGULayer(2)
    >>> layer.params[:] = 0.0        # silence the recurrent path
    >>> layer._growBuffers(); layer._growBuffers()
    >>> def step(values):
    ...     out = layer.activate(array(values))
    ...     layer.offset += 1
    ...     return out

Gate open: the candidate passes through.

    >>> first = step([20.0, 20.0,  1.5, -1.5])
    >>> bool(first[0] > 0.8), bool(first[1] < -0.8)
    (True, True)

Gate shut: the previous value is held, whatever the candidate says.

    >>> second = step([-20.0, -20.0,  5.0, 5.0])
    >>> bool(abs(second - first).max() < 1e-6)
    True

That is both jobs at once. A GRU can do them separately -- hold the value while
still letting the candidate see it -- and this layer is what remains when that
freedom is removed.


Equivalence with a GRU whose gates agree
========================================

Forcing a GRU's reset and update gates to the same value reproduces this layer.
The check drives both by hand with their recurrent weights zeroed, so only the
gating arithmetic is compared.

    >>> from numpy import allclose
    >>> mgu, gru = MGULayer(2), GRULayer(2)
    >>> mgu.params[:] = 0.0
    >>> gru.params[:] = 0.0
    >>> for layer in (mgu, gru):
    ...     layer._growBuffers(); layer._growBuffers()
    >>> gateValues, candidateValues = [0.7, -0.4], [1.5, -1.5]
    >>> a = mgu.activate(array(gateValues + candidateValues))
    >>> b = gru.activate(array(gateValues + gateValues + candidateValues))
    >>> bool(allclose(a, b))
    True


Gradients
=========

    >>> from pybrain.tests.helpers import gradientCheck
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> import contextlib, io
    >>> from numpy import random
    >>> def build(dim, recurrent):
    ...     net = RecurrentNetwork()
    ...     hidden = MGULayer(dim)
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
    >>> buildNetwork(2, 3, 1, hiddenclass=MGULayer).activate([1.0, 2.0]).shape
    (1,)

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
