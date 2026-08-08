"""Gated recurrent units.

The GRU of Cho et al. (2014) drops the separate cell state that LSTM keeps and
works directly on the output. Two gates remain: an update gate deciding how
much of the previous output survives, and a reset gate deciding how much of it
the candidate activation is allowed to see.

    r_t = sigmoid(x_r + U_r h_{t-1})
    z_t = sigmoid(x_z + U_z h_{t-1})
    c_t = tanh(x_c + U_c (r_t * h_{t-1}))
    h_t = (1 - z_t) h_{t-1} + z_t c_t

Why this layer owns its recurrent weights
-----------------------------------------

Every other recurrent layer in PyBrain takes its recurrence from an explicit
``addRecurrentConnection``, and gets the feed-forward and recurrent parts of
its input already summed. That works for LSTM because its gates only ever need
that sum.

It does not work for a GRU. The reset gate has to act on the recurrent
contribution *alone*, before the candidate sees it, and a summed input buffer
cannot be taken apart again. This layer therefore carries U_r, U_z and U_c
itself and needs no recurrent connection:

    >>> from pybrain.structure import GRULayer, LinearLayer, FullConnection
    >>> from pybrain.structure import RecurrentNetwork
    >>> net = RecurrentNetwork()
    >>> hidden = GRULayer(4)
    >>> net.addInputModule(LinearLayer(2, name='in'))
    >>> net.addModule(hidden)
    >>> net.addOutputModule(LinearLayer(1, name='out'))
    >>> net.addConnection(FullConnection(net['in'], hidden))
    >>> net.addConnection(FullConnection(hidden, net['out']))
    >>> net.sortModules()

Adding a recurrent connection on top is not an error -- it gives the gates a
second, unreset view of the previous output -- but it is not needed, and the
layer is complete without it.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh, dot, outer

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class GRULayer(NeuronLayer, ParameterContainer):
    """A layer of gated recurrent units.

    The input is ordered by role: first the `dim` reset-gate inputs, then the
    update-gate inputs, then the candidate inputs -- 3 inputs per unit against
    the 4 an LSTM cell needs.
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
            ('resetgate', dim),
            ('updategate', dim),
            ('candidate', dim),
            ('resetx', dim),
            ('updatex', dim),
            ('candidatex', dim),
            # error arriving from the timestep after this one; the internal
            # recurrence has no connection to carry it, so the layer does
            ('outFuture', dim),
        ]

        Module.__init__(self, 3 * dim, dim, name)
        ParameterContainer.__init__(self, 3 * dim * dim)
        self._setParameters(self.params)
        self._setDerivatives(self.derivs)

    def _sliced(self, flat):
        dim = self.outdim
        square = dim * dim
        return (flat[:square].reshape(dim, dim),
                flat[square:2 * square].reshape(dim, dim),
                flat[2 * square:].reshape(dim, dim))

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        self.resetWeights, self.updateWeights, self.candidateWeights = \
            self._sliced(self.params)

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        self.resetDerivs, self.updateDerivs, self.candidateDerivs = \
            self._sliced(self.derivs)

    def _previous(self):
        """The output of the last timestep, or zeros at the first."""
        if self.offset == 0:
            return zeros(self.outdim)
        return self.outputbuffer[self.offset - 1]

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        dim = self.outdim
        t = self.offset
        previous = self._previous()

        self.resetx[t] = inbuf[:dim] + dot(self.resetWeights, previous)
        self.updatex[t] = inbuf[dim:dim * 2] + dot(self.updateWeights, previous)
        self.resetgate[t] = sigmoid(self.resetx[t])
        self.updategate[t] = sigmoid(self.updatex[t])

        gated = self.resetgate[t] * previous
        self.candidatex[t] = inbuf[dim * 2:] + dot(self.candidateWeights, gated)
        self.candidate[t] = tanh(self.candidatex[t])

        outbuf[:] = ((1 - self.updategate[t]) * previous
                     + self.updategate[t] * self.candidate[t])

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        dim = self.outdim
        t = self.offset
        previous = self._previous()
        gated = self.resetgate[t] * previous

        # the error at this output is what the network sends back plus what
        # the layer's own recurrence sent back from the next timestep
        outError = outerr + self.outFuture[t]

        updateError = (outError * (self.candidate[t] - previous)
                       * sigmoidPrime(self.updatex[t]))
        candidateError = (outError * self.updategate[t]
                          * tanhPrime(self.candidatex[t]))
        gatedError = dot(self.candidateWeights.T, candidateError)
        resetError = gatedError * previous * sigmoidPrime(self.resetx[t])

        if t > 0:
            self.outFuture[t - 1] = (outError * (1 - self.updategate[t])
                                     + dot(self.resetWeights.T, resetError)
                                     + dot(self.updateWeights.T, updateError)
                                     + gatedError * self.resetgate[t])

        self.resetDerivs += outer(resetError, previous)
        self.updateDerivs += outer(updateError, previous)
        self.candidateDerivs += outer(candidateError, gated)

        inerr[:dim] = resetError
        inerr[dim:dim * 2] = updateError
        inerr[dim * 2:] = candidateError

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return inputIndex % self.dim
        if outputIndex is not None:
            return outputIndex
