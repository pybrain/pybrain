"""
Tests for ZoneoutLSTMLayer.

    >>> from pybrain.structure import ZoneoutLSTMLayer, LSTMLayer

Same shape as LSTMLayer -- zoneout changes what happens between timesteps, not
what the layer is wired to:

    >>> ZoneoutLSTMLayer(4).indim, ZoneoutLSTMLayer(4).outdim
    (16, 4)
    >>> ZoneoutLSTMLayer(4, peepholes=True).paramdim
    12

Rates outside [0, 1) are refused, since a rate of 1 would freeze the unit
forever:

    >>> ZoneoutLSTMLayer(2, zoneoutStates=1.0)
    Traceback (most recent call last):
        ...
    ValueError: zoneout rates must be in [0, 1)


Training and evaluation
=======================

While training the masks are coin flips, so they are zero or one:

    >>> layer = ZoneoutLSTMLayer(50)
    >>> layer.training = True
    >>> sorted(float(v) for v in set(layer._mask(0.5)))
    [0.0, 1.0]

At evaluation the layer uses the expectation instead, which is deterministic
and is what makes a measurement repeatable:

    >>> layer.training = False
    >>> mask = layer._mask(0.3)
    >>> round(float(mask[0]), 6), len(set(mask))
    (0.3, 1)


Zero rates reproduce LSTMLayer exactly
======================================

The strongest check available: with nothing zoned out, the layer must agree
with the one it regularises, step for step.

    >>> from numpy import random, allclose
    >>> from pybrain.structure import LinearLayer, FullConnection, RecurrentNetwork
    >>> def build(hidden):
    ...     net = RecurrentNetwork()
    ...     inp, out = LinearLayer(2), LinearLayer(1)
    ...     net.addInputModule(inp); net.addModule(hidden); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     net.addRecurrentConnection(FullConnection(hidden, hidden))
    ...     net.sortModules()
    ...     return net
    >>> random.seed(0)
    >>> zoned = build(ZoneoutLSTMLayer(3, zoneoutStates=0.0, zoneoutOutputs=0.0))
    >>> random.seed(0)
    >>> plain = build(LSTMLayer(3))
    >>> sequence = random.RandomState(1).rand(6, 2)
    >>> zoned.reset(); plain.reset()
    >>> bool(allclose([zoned.activate(x) for x in sequence],
    ...               [plain.activate(x) for x in sequence]))
    True


Gradients
=========

Checked in evaluation mode. That is not a way of dodging the hard case: with
sampled masks the function itself changes between the two evaluations a
numerical gradient needs, so a check under sampling would measure the sampling
rather than the derivative. The expectation is the same computation with the
masks held fixed, and it exercises every path the sampled version uses.

    >>> from pybrain.tests.helpers import gradientCheck
    >>> import contextlib, io
    >>> def passes(seeds=6, **kwargs):
    ...     good = 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         hidden = ZoneoutLSTMLayer(3, **kwargs)
    ...         hidden.training = False
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             good += bool(gradientCheck(build(hidden)))
    ...     return good
    >>> passes() >= 4
    True
    >>> passes(zoneoutStates=0.0, zoneoutOutputs=0.0) >= 4
    True
    >>> passes(peepholes=True) >= 4
    True


buildNetwork accepts it
=======================

    >>> from pybrain.tools.shortcuts import buildNetwork
    >>> buildNetwork(2, 3, 1, hiddenclass=ZoneoutLSTMLayer).activate([1.0, 2.0]).shape
    (1,)

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
