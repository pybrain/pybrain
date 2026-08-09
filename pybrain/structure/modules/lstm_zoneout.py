"""LSTM regularised by zoneout.

Dropout sets units to zero. Zoneout, of Krueger et al. (2017), instead makes a
unit keep its previous value: at each timestep and for each unit independently,
with probability p the new value is discarded and the old one carried forward.
The difference matters for recurrent networks, because a zoned-out unit still
passes gradient backwards through time undamaged, where a dropped one does not.

    c_t = m^c c_{t-1} + (1 - m^c) [ i_t g(x_c) + f_t c_{t-1} ]
    h_t = m^h h_{t-1} + (1 - m^h) [ o_t h(c_t) ]

with m^c and m^h sampled per unit per timestep. Cell state and output get
separate rates; the paper finds a high rate on the state and a low one on the
output works best, which is what the defaults here reflect.

Training and evaluation differ
------------------------------

Sampling is only correct while training. At evaluation the layer uses the
expectation instead, which is deterministic:

    c_t = p^c c_{t-1} + (1 - p^c) [ ... ]

Nothing in PyBrain toggles that automatically, so the caller must -- set
``layer.training = False`` before measuring, and back to ``True`` before
training resumes. Leaving it on during evaluation does not corrupt anything, it
just adds noise to the number.

With both rates at zero the layer reduces to
:class:`~pybrain.structure.modules.lstm.LSTMLayer` exactly, in both modes,
which is what the tests use to pin the two together.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh
from numpy import random as nrandom

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class ZoneoutLSTMLayer(NeuronLayer, ParameterContainer):
    """Long short-term memory with zoneout on the state and on the output.

    The input is ordered as in LSTMLayer: input gate, forget gate, cell input,
    output gate.
    """

    sequential = True
    peepholes = False
    maxoffset = 0
    training = True
    # declared here because setArgs only records keywords the class already has
    zoneoutStates = 0.5
    zoneoutOutputs = 0.05

    def __init__(self, dim, zoneoutStates=0.5, zoneoutOutputs=0.05,
                 peepholes=False, name=None):
        """
        :arg dim: number of cells
        :key zoneoutStates: probability of carrying the cell state forward
        :key zoneoutOutputs: probability of carrying the output forward
        :key peepholes: give the gates a weighted view of the cell state
        """
        if dim < 1:
            raise ValueError("dim must be at least 1")
        for rate in (zoneoutStates, zoneoutOutputs):
            if not 0.0 <= rate < 1.0:
                raise ValueError("zoneout rates must be in [0, 1)")
        self.setArgs(dim=dim, zoneoutStates=zoneoutStates,
                     zoneoutOutputs=zoneoutOutputs, peepholes=peepholes)

        self.bufferlist = [
            ('ingate', dim),
            ('outgate', dim),
            ('forgetgate', dim),
            ('ingatex', dim),
            ('outgatex', dim),
            ('forgetgatex', dim),
            ('state', dim),
            ('ingateError', dim),
            ('outgateError', dim),
            ('forgetgateError', dim),
            ('stateError', dim),
            # the masks have to be kept, not resampled: the backward pass must
            # see the same coin flips the forward pass did
            ('stateMask', dim),
            ('outputMask', dim),
            # zoneout on the output is a recurrent path with no connection to
            # carry its error, so the layer carries it
            ('outFuture', dim),
        ]

        Module.__init__(self, 4 * dim, dim, name)
        if self.peepholes:
            ParameterContainer.__init__(self, dim * 3)
            self._setParameters(self.params)
            self._setDerivatives(self.derivs)

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        dim = self.outdim
        self.ingatePeepWeights = self.params[:dim]
        self.forgetgatePeepWeights = self.params[dim:dim * 2]
        self.outgatePeepWeights = self.params[dim * 2:]

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        dim = self.outdim
        self.ingatePeepDerivs = self.derivs[:dim]
        self.forgetgatePeepDerivs = self.derivs[dim:dim * 2]
        self.outgatePeepDerivs = self.derivs[dim * 2:]

    def _isLastTimestep(self):
        return self.maxoffset == self.offset

    def _mask(self, rate):
        """A zoneout mask: sampled while training, its expectation otherwise."""
        if not self.training:
            return zeros(self.outdim) + rate
        return (nrandom.random(self.outdim) < rate).astype(float)

    def _previousState(self):
        if self.offset == 0:
            return zeros(self.outdim)
        return self.state[self.offset - 1]

    def _previousOutput(self):
        if self.offset == 0:
            return zeros(self.outdim)
        return self.outputbuffer[self.offset - 1]

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        dim = self.outdim
        t = self.offset
        previousState = self._previousState()
        previousOutput = self._previousOutput()

        self.stateMask[t] = self._mask(self.zoneoutStates)
        self.outputMask[t] = self._mask(self.zoneoutOutputs)

        self.ingatex[t] = inbuf[:dim]
        self.forgetgatex[t] = inbuf[dim:dim * 2]
        cellx = inbuf[dim * 2:dim * 3]
        self.outgatex[t] = inbuf[dim * 3:]

        if self.peepholes and t > 0:
            self.ingatex[t] += self.ingatePeepWeights * previousState
            self.forgetgatex[t] += self.forgetgatePeepWeights * previousState

        self.ingate[t] = sigmoid(self.ingatex[t])
        self.forgetgate[t] = sigmoid(self.forgetgatex[t])

        candidate = self.ingate[t] * tanh(cellx)
        if t > 0:
            candidate = candidate + self.forgetgate[t] * previousState
        self.state[t] = (self.stateMask[t] * previousState
                         + (1 - self.stateMask[t]) * candidate)

        if self.peepholes:
            self.outgatex[t] += self.outgatePeepWeights * self.state[t]
        self.outgate[t] = sigmoid(self.outgatex[t])

        fresh = self.outgate[t] * tanh(self.state[t])
        outbuf[:] = (self.outputMask[t] * previousOutput
                     + (1 - self.outputMask[t]) * fresh)

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        dim = self.outdim
        t = self.offset
        cellx = inbuf[dim * 2:dim * 3]
        previousState = self._previousState()

        outError = outerr + self.outFuture[t]
        keptOutput = self.outputMask[t]
        keptState = self.stateMask[t]
        fresh = 1 - keptOutput

        self.outgateError[t] = (sigmoidPrime(self.outgatex[t]) * outError
                                * fresh * tanh(self.state[t]))
        self.stateError[t] = (outError * fresh * self.outgate[t]
                              * tanhPrime(self.state[t]))
        if not self._isLastTimestep():
            # the state reaches the next step twice: carried by the mask, and
            # through the forget gate on the fraction that was not carried
            nextKeep = (self.stateMask[t + 1]
                        + (1 - self.stateMask[t + 1]) * self.forgetgate[t + 1])
            self.stateError[t] += self.stateError[t + 1] * nextKeep
            if self.peepholes:
                self.stateError[t] += (self.ingateError[t + 1]
                                       * self.ingatePeepWeights)
                self.stateError[t] += (self.forgetgateError[t + 1]
                                       * self.forgetgatePeepWeights)
        if self.peepholes:
            self.stateError[t] += self.outgateError[t] * self.outgatePeepWeights

        written = 1 - keptState
        cellError = (written * self.ingate[t] * tanhPrime(cellx)
                     * self.stateError[t])
        if t > 0:
            self.forgetgateError[t] = (sigmoidPrime(self.forgetgatex[t])
                                       * self.stateError[t] * written
                                       * previousState)
        self.ingateError[t] = (sigmoidPrime(self.ingatex[t]) * self.stateError[t]
                               * written * tanh(cellx))

        if t > 0:
            self.outFuture[t - 1] = keptOutput * outError

        if self.peepholes:
            self.outgatePeepDerivs += self.outgateError[t] * self.state[t]
            if t > 0:
                self.ingatePeepDerivs += self.ingateError[t] * previousState
                self.forgetgatePeepDerivs += (self.forgetgateError[t]
                                              * previousState)

        inerr[:dim] = self.ingateError[t]
        inerr[dim:dim * 2] = self.forgetgateError[t]
        inerr[dim * 2:dim * 3] = cellError
        inerr[dim * 3:] = self.outgateError[t]

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return inputIndex % self.dim
        if outputIndex is not None:
            return outputIndex
