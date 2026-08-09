"""LSTM whose input and forget gates are one gate.

The standard cell decides separately what to write and what to keep. Coupling
the two ties them together as ``f = 1 - i``: whatever fraction of the cell is
overwritten is exactly the fraction that is forgotten, and the state cannot
both grow without bound and stay unwritten.

    i_t = sigmoid(x_i)
    s_t = i_t g(x_c) + (1 - i_t) s_{t-1}
    o_t = sigmoid(x_o)
    y_t = o_t h(s_t)

That is one gate fewer than :class:`~pybrain.structure.modules.lstm.LSTMLayer`
and therefore three inputs per cell rather than four. Greff et al. (2017)
find the variant performs on par with the full formulation while being cheaper,
which makes it a reasonable default rather than a curiosity.

It is also the closest relative of
:class:`~pybrain.structure.modules.lstm_multi_cell.MultiCellLSTMLayer` in this
library: both remove a degree of freedom by making one gate serve two purposes.
The multi-cell block shares a gate across *cells*; the coupled gate shares one
across the *write and forget decision*. Setting them side by side is the point
of having both.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class CoupledLSTMLayer(NeuronLayer, ParameterContainer):
    """Long short-term memory with a coupled input and forget gate.

    The input is ordered by role: first the `dim` input-gate inputs, then the
    cell inputs, then the output-gate inputs.
    """

    sequential = True
    peepholes = False
    maxoffset = 0

    def __init__(self, dim, peepholes=False, name=None):
        """
        :arg dim: number of cells
        :key peepholes: give the gates a weighted view of the cell state
        """
        if dim < 1:
            raise ValueError("dim must be at least 1")
        self.setArgs(dim=dim, peepholes=peepholes)

        self.bufferlist = [
            ('ingate', dim),
            ('outgate', dim),
            ('ingatex', dim),
            ('outgatex', dim),
            ('state', dim),
            ('ingateError', dim),
            ('outgateError', dim),
            ('stateError', dim),
        ]

        Module.__init__(self, 3 * dim, dim, name)
        # two sets of peephole weights, not three: the forget gate is the input
        # gate and shares its view of the state
        if self.peepholes:
            ParameterContainer.__init__(self, dim * 2)
            self._setParameters(self.params)
            self._setDerivatives(self.derivs)

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        dim = self.outdim
        self.ingatePeepWeights = self.params[:dim]
        self.outgatePeepWeights = self.params[dim:]

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        dim = self.outdim
        self.ingatePeepDerivs = self.derivs[:dim]
        self.outgatePeepDerivs = self.derivs[dim:]

    def _isLastTimestep(self):
        return self.maxoffset == self.offset

    def _previousState(self):
        if self.offset == 0:
            return zeros(self.outdim)
        return self.state[self.offset - 1]

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        dim = self.outdim
        t = self.offset
        previous = self._previousState()

        self.ingatex[t] = inbuf[:dim]
        cellx = inbuf[dim:dim * 2]
        self.outgatex[t] = inbuf[dim * 2:]

        if self.peepholes and t > 0:
            self.ingatex[t] += self.ingatePeepWeights * previous
        self.ingate[t] = sigmoid(self.ingatex[t])

        # one gate, two jobs: what is written is what is not kept
        self.state[t] = (self.ingate[t] * tanh(cellx)
                         + (1 - self.ingate[t]) * previous)

        if self.peepholes:
            self.outgatex[t] += self.outgatePeepWeights * self.state[t]
        self.outgate[t] = sigmoid(self.outgatex[t])

        outbuf[:] = self.outgate[t] * tanh(self.state[t])

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        dim = self.outdim
        t = self.offset
        cellx = inbuf[dim:dim * 2]
        previous = self._previousState()

        self.outgateError[t] = (sigmoidPrime(self.outgatex[t]) * outerr
                                * tanh(self.state[t]))
        self.stateError[t] = (outerr * self.outgate[t]
                              * tanhPrime(self.state[t]))
        if not self._isLastTimestep():
            # the coupled gate makes the keep-fraction 1 - i rather than f
            self.stateError[t] += (self.stateError[t + 1]
                                   * (1 - self.ingate[t + 1]))
            if self.peepholes:
                self.stateError[t] += (self.ingateError[t + 1]
                                       * self.ingatePeepWeights)
        if self.peepholes:
            self.stateError[t] += self.outgateError[t] * self.outgatePeepWeights

        cellError = self.ingate[t] * tanhPrime(cellx) * self.stateError[t]
        # the gate now moves the state in two directions at once, so its error
        # carries the difference between what is written and what is replaced
        self.ingateError[t] = (sigmoidPrime(self.ingatex[t]) * self.stateError[t]
                               * (tanh(cellx) - previous))

        if self.peepholes:
            self.outgatePeepDerivs += self.outgateError[t] * self.state[t]
            if t > 0:
                self.ingatePeepDerivs += self.ingateError[t] * previous

        inerr[:dim] = self.ingateError[t]
        inerr[dim:dim * 2] = cellError
        inerr[dim * 2:] = self.outgateError[t]

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return inputIndex % self.dim
        if outputIndex is not None:
            return outputIndex
