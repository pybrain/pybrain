"""
Tests for PhasedLSTMLayer.

    >>> from pybrain.structure import PhasedLSTMLayer

One input more than an LSTM layer of the same size, the extra one carrying the
current time:

    >>> PhasedLSTMLayer(3).indim, PhasedLSTMLayer(3).outdim
    (13, 3)

The period and the offset are learnt, one of each per cell:

    >>> PhasedLSTMLayer(3).paramdim
    6

    >>> PhasedLSTMLayer(3, onRatio=0.0)
    Traceback (most recent call last):
        ...
    ValueError: onRatio must be in (0, 1]


The gate has three regimes
==========================

Opening, closing, and a leak while shut. Reading them off directly, with the
period fixed at 1 and no offset so that the phase is the time itself:

    >>> from numpy import array, log
    >>> layer = PhasedLSTMLayer(1, onRatio=0.5, leak=0.01)
    >>> layer.params[:] = [log(1.0), 0.0]      # tau = 1, shift = 0
    >>> def gateAt(time):
    ...     layer.reset()
    ...     _ = layer.activate(array([0.0, 0.0, 0.0, 0.0, time]))
    ...     return round(float(layer.timegate[0][0]), 4)

Rising through the first quarter, since onRatio is 0.5:

    >>> gateAt(0.0), gateAt(0.125), gateAt(0.25)
    (0.0, 0.5, 1.0)

Falling through the second:

    >>> gateAt(0.375), gateAt(0.49)
    (0.5, 0.04)

And shut for the rest of the cycle, where only the leak passes:

    >>> gateAt(0.75), gateAt(0.9)
    (0.0075, 0.009)

The closing ramp reaches zero exactly at the end of the open window, where the
leak takes over -- so the gate steps from 0 up to leak * r_on at that point.
The discontinuity is in the published formulation and is not smoothed over here:

    >>> gateAt(0.4999), gateAt(0.5)
    (0.0004, 0.005)

The cycle then repeats, which is the whole point of the layer:

    >>> gateAt(1.25) == gateAt(0.25)
    True


A shut cell holds its state exactly
===================================

Not decayed, held. That is the difference from a forget gate.

    >>> layer = PhasedLSTMLayer(1, onRatio=0.5, leak=0.0)
    >>> layer.params[:] = [log(1.0), 0.0]
    >>> layer._growBuffers(); layer._growBuffers()
    >>> def step(gateInputs, time):
    ...     out = layer.activate(array(gateInputs + [time]))
    ...     layer.offset += 1
    ...     return out

Write while open, at the peak of the cycle:

    >>> _ = step([20.0, 0.0, 3.0, 20.0], 0.25)
    >>> round(float(layer.state[0][0]), 4)
    0.9951

Now shut, and asking hard for a change: nothing moves.

    >>> _ = step([20.0, 20.0, -3.0, 20.0], 0.75)
    >>> round(float(layer.state[1][0]), 4)
    0.9951


Gradients
=========

The usual helper is not usable here, and the reason is worth stating rather
than working around silently. With the gate shut for most of a cycle the layer
attenuates almost everything, so a large share of the parameters end up with
true gradients around 1e-9, where the helper's relative measure compares two
numbers that are both rounding error. It reports those as failures.

Every gradient large enough to mean anything is checked instead, using the same
measure the helper uses, and the count of those is reported so the check cannot
quietly pass by testing nothing.

    >>> from pybrain.tests.helpers import buildAppropriateDataset
    >>> from pybrain.supervised import BackpropTrainer
    >>> from pybrain.structure import LinearLayer, FullConnection
    >>> from pybrain.structure import RecurrentNetwork, BiasUnit
    >>> from numpy import random
    >>> def build(dim, **kwargs):
    ...     net = RecurrentNetwork()
    ...     hidden = PhasedLSTMLayer(dim, **kwargs)
    ...     inp, out, bias = LinearLayer(2), LinearLayer(1), BiasUnit()
    ...     net.addInputModule(inp); net.addModule(hidden)
    ...     net.addModule(bias); net.addOutputModule(out)
    ...     net.addConnection(FullConnection(inp, hidden))
    ...     net.addConnection(FullConnection(bias, hidden))
    ...     net.addConnection(FullConnection(hidden, out))
    ...     net.addRecurrentConnection(FullConnection(hidden, hidden))
    ...     net.sortModules()
    ...     return net
    >>> def worstAboveNoise(dim, seeds=4, floor=1e-6, **kwargs):
    ...     worst, counted = 0.0, 0
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         net = build(dim, **kwargs)
    ...         data = buildAppropriateDataset(net)
    ...         trainer = BackpropTrainer(net); trainer.setData(data)
    ...         for sequence in trainer._checkGradient(data, True):
    ...             for analytic, numeric in sequence:
    ...                 if abs(numeric) < floor:
    ...                     continue
    ...                 counted += 1
    ...                 worst = max(worst,
    ...                             abs((analytic + numeric) / (analytic - numeric)))
    ...     return worst, counted

At the paper's duty cycle, where the gate is shut most of the time:

    >>> worst, counted = worstAboveNoise(3)
    >>> counted > 10, worst < 3e-4
    (True, True)

And with the gate always active, which exercises every path far more often:

    >>> worst, counted = worstAboveNoise(3, onRatio=1.0)
    >>> counted > 100, worst < 3e-4
    (True, True)

    >>> worst, counted = worstAboveNoise(1, onRatio=1.0)
    >>> counted > 100, worst < 3e-4
    (True, True)

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
