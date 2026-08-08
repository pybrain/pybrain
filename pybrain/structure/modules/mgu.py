"""Minimal gated units: one gate, and the lower end of the family.

A GRU has two gates, an LSTM cell three. The minimal gated unit of Zhou et al.
(2016) has one, used for both jobs a GRU splits: it decides how much of the
previous value survives *and* how much of it the candidate is allowed to see.

    f_t = sigmoid(x_f + U_f h_{t-1})
    c_t = tanh(x_c + U_c (f_t * h_{t-1}))
    h_t = (1 - f_t) h_{t-1} + f_t c_t

Setting reset equal to update in
:class:`~pybrain.structure.modules.gru.GRULayer` gives exactly this, which is
the cleanest way to see what the second gate was buying. Two inputs per unit
against a GRU's three and an LSTM cell's four.

The same idea reached the LSTM side of the family as JANET (van der Westhuizen
and Lasenby, 2018), which keeps a separate cell state and drops the input and
output gates instead. The two are near-relatives arrived at from opposite
directions; this library implements the GRU-side version, because its recurrent
structure is already here in :class:`GRULayer` and because it needs no cell
state to carry.

Like GRULayer, and for the same reason, this layer owns its recurrent weights:
the gate has to act on the recurrent contribution before the candidate sees it,
which a summed input buffer cannot support.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh, dot, outer

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class MGULayer(NeuronLayer, ParameterContainer):
    """A layer of minimal gated units.

    The input is ordered by role: first the `dim` gate inputs, then the
    candidate inputs.
    """

    sequential = True
    maxoffset = 0

    def __init__(self, dim, name=None):
        """
        :arg dim: number of units
        """
        if dim < 1:
            raise ValueError("dim must be at least 1")
        self.setArgs(dim=dim)

        self.bufferlist = [
            ('gate', dim),
            ('candidate', dim),
            ('gatex', dim),
            ('candidatex', dim),
            ('outFuture', dim),
        ]

        Module.__init__(self, 2 * dim, dim, name)
        ParameterContainer.__init__(self, 2 * dim * dim)
        self._setParameters(self.params)
        self._setDerivatives(self.derivs)

    def _sliced(self, flat):
        dim = self.outdim
        square = dim * dim
        return (flat[:square].reshape(dim, dim),
                flat[square:].reshape(dim, dim))

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        self.gateWeights, self.candidateWeights = self._sliced(self.params)

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        self.gateDerivs, self.candidateDerivs = self._sliced(self.derivs)

    def _previous(self):
        if self.offset == 0:
            return zeros(self.outdim)
        return self.outputbuffer[self.offset - 1]

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        dim = self.outdim
        t = self.offset
        previous = self._previous()

        self.gatex[t] = inbuf[:dim] + dot(self.gateWeights, previous)
        self.gate[t] = sigmoid(self.gatex[t])

        gated = self.gate[t] * previous
        self.candidatex[t] = inbuf[dim:] + dot(self.candidateWeights, gated)
        self.candidate[t] = tanh(self.candidatex[t])

        outbuf[:] = ((1 - self.gate[t]) * previous
                     + self.gate[t] * self.candidate[t])

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        dim = self.outdim
        t = self.offset
        previous = self._previous()
        gated = self.gate[t] * previous

        outError = outerr + self.outFuture[t]

        candidateError = (outError * self.gate[t]
                          * tanhPrime(self.candidatex[t]))
        gatedError = dot(self.candidateWeights.T, candidateError)
        # the gate is used twice -- once to interpolate, once to mask what the
        # candidate sees -- so both uses contribute to its error
        gateError = ((outError * (self.candidate[t] - previous)
                      + gatedError * previous)
                     * sigmoidPrime(self.gatex[t]))

        if t > 0:
            self.outFuture[t - 1] = (outError * (1 - self.gate[t])
                                     + dot(self.gateWeights.T, gateError)
                                     + gatedError * self.gate[t])

        self.gateDerivs += outer(gateError, previous)
        self.candidateDerivs += outer(candidateError, gated)

        inerr[:dim] = gateError
        inerr[dim:] = candidateError

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return inputIndex % self.dim
        if outputIndex is not None:
            return outputIndex
