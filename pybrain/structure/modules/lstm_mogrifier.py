"""Mogrifier LSTM: input and previous state modulate each other first.

An LSTM cell mixes its input and its previous output only through the gate
weights, and only additively. The mogrifier of Melis et al. (2020) lets them
modulate each other multiplicatively before that, in alternating rounds:

    x^1 = 2 sigmoid(Q^1 h^0) * x^-1
    h^2 = 2 sigmoid(R^2 x^1) * h^0
    x^3 = 2 sigmoid(Q^3 h^2) * x^1
    ...

with x^-1 the raw input and h^0 the previous output. Each round scales one of
the two by a gate computed from the other, the factor of two making the
identity the expected starting point rather than a shrink. After `rounds`
rounds the survivors go into an otherwise ordinary LSTM cell. Setting
``rounds=0`` gives that cell unchanged.

This layer is a whole cell, not a gate-input layer
--------------------------------------------------

Every other LSTM variant here takes 4c pre-summed gate inputs and leaves the
weights to connections. That cannot work for a mogrifier, which has to see the
raw input and the raw previous output *separately* and before any weight
touches them. So this layer owns its input weights, its recurrent weights and
the mogrifier matrices, and its interface is different:

    ``indim`` is the size of the raw input, ``outdim`` the number of cells.

Wire the input straight in and take the output straight out; add no recurrent
connection, and expect no gate structure in between:

    >>> from pybrain.structure import MogrifierLSTMLayer, LinearLayer
    >>> from pybrain.structure import FullConnection, RecurrentNetwork
    >>> net = RecurrentNetwork()
    >>> hidden = MogrifierLSTMLayer(3, 4, rounds=2)
    >>> net.addInputModule(LinearLayer(3, name='in'))
    >>> net.addModule(hidden)
    >>> net.addOutputModule(LinearLayer(1, name='out'))
    >>> net.addConnection(FullConnection(net['in'], hidden))
    >>> net.addConnection(FullConnection(hidden, net['out']))
    >>> net.sortModules()

``buildNetwork`` cannot construct one, for the same reason: it wires hidden
layers assuming the gate-input convention.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh, dot, outer

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class MogrifierLSTMLayer(NeuronLayer, ParameterContainer):
    """An LSTM cell whose input and previous output modulate each other first.

    Odd rounds scale the input by a gate read off the previous output; even
    rounds scale the previous output by a gate read off the input.
    """

    sequential = True
    maxoffset = 0
    inputSize = 1
    cells = 1
    rounds = 4

    def __init__(self, inputSize, cells, rounds=4, name=None):
        """
        :arg inputSize: width of the raw input
        :arg cells: number of memory cells
        :key rounds: mogrifier rounds; 0 gives a plain LSTM cell
        """
        if inputSize < 1 or cells < 1:
            raise ValueError("inputSize and cells must both be at least 1")
        if rounds < 0:
            raise ValueError("rounds must not be negative")
        self.setArgs(inputSize=inputSize, cells=cells, rounds=rounds)

        self.bufferlist = [
            ('ingate', cells),
            ('forgetgate', cells),
            ('outgate', cells),
            ('gatex', 4 * cells),
            ('cellact', cells),
            ('state', cells),
            ('stateError', cells),
            ('xfinal', inputSize),
            ('hfinal', cells),
            # the recurrence is internal, so its error has no connection to
            # travel along and the layer carries it
            ('outFuture', cells),
        ]
        # one gate per round, plus the value it scaled, both needed backwards
        for r in range(1, rounds + 1):
            size = inputSize if r % 2 else cells
            self.bufferlist.append(('mogGate%d' % r, size))
            self.bufferlist.append(('mogBefore%d' % r, size))

        Module.__init__(self, inputSize, cells, name)
        count = (4 * cells * inputSize      # input weights
                 + 4 * cells * cells        # recurrent weights
                 + rounds * cells * inputSize)   # mogrifier matrices
        ParameterContainer.__init__(self, count)
        self._setParameters(self.params)
        self._setDerivatives(self.derivs)

    def _carve(self, flat):
        """Split the flat parameter vector into the matrices it stands for."""
        cells, inputSize = self.cells, self.inputSize
        at = 4 * cells * inputSize
        inputWeights = flat[:at].reshape(4 * cells, inputSize)
        recurrentWeights = flat[at:at + 4 * cells * cells].reshape(4 * cells, cells)
        at += 4 * cells * cells
        mogrifiers = []
        for r in range(1, self.rounds + 1):
            block = flat[at:at + cells * inputSize]
            # odd rounds map the state into input space, even rounds the reverse
            shape = (inputSize, cells) if r % 2 else (cells, inputSize)
            mogrifiers.append(block.reshape(shape))
            at += cells * inputSize
        return inputWeights, recurrentWeights, mogrifiers

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        (self.inputWeights, self.recurrentWeights,
         self.mogrifiers) = self._carve(self.params)

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        (self.inputDerivs, self.recurrentDerivs,
         self.mogrifierDerivs) = self._carve(self.derivs)

    def _isLastTimestep(self):
        return self.maxoffset == self.offset

    def _previousState(self):
        if self.offset == 0:
            return zeros(self.cells)
        return self.state[self.offset - 1]

    def _previousOutput(self):
        if self.offset == 0:
            return zeros(self.cells)
        return self.outputbuffer[self.offset - 1]

    def _mogrify(self, x, h):
        """Run the alternating modulation, recording what backward needs."""
        t = self.offset
        for r in range(1, self.rounds + 1):
            matrix = self.mogrifiers[r - 1]
            if r % 2:                       # odd: the state scales the input
                gate = sigmoid(dot(matrix, h))
                getattr(self, 'mogBefore%d' % r)[t] = x
                x = 2.0 * gate * x
            else:                           # even: the input scales the state
                gate = sigmoid(dot(matrix, x))
                getattr(self, 'mogBefore%d' % r)[t] = h
                h = 2.0 * gate * h
            getattr(self, 'mogGate%d' % r)[t] = gate
        return x, h

    def _mogrifyBack(self, dx, dh):
        """Push errors back through the rounds, newest first."""
        t = self.offset
        for r in range(self.rounds, 0, -1):
            matrix = self.mogrifiers[r - 1]
            derivs = self.mogrifierDerivs[r - 1]
            gate = getattr(self, 'mogGate%d' % r)[t]
            before = getattr(self, 'mogBefore%d' % r)[t]
            if r % 2:                       # this round produced x
                gateError = dx * 2.0 * before * gate * (1.0 - gate)
                dx = dx * 2.0 * gate
                derivs += outer(gateError, self._roundState(r))
                dh = dh + dot(matrix.T, gateError)
            else:                           # this round produced h
                gateError = dh * 2.0 * before * gate * (1.0 - gate)
                dh = dh * 2.0 * gate
                derivs += outer(gateError, self._roundInput(r))
                dx = dx + dot(matrix.T, gateError)
        return dx, dh

    def _roundState(self, r):
        """The state vector round r read its gate from."""
        t = self.offset
        # the state as it stood before this round: the last even round's output
        for earlier in range(r - 1, 0, -1):
            if earlier % 2 == 0:
                return (2.0 * getattr(self, 'mogGate%d' % earlier)[t]
                        * getattr(self, 'mogBefore%d' % earlier)[t])
        return self._previousOutput()

    def _roundInput(self, r):
        """The input vector round r read its gate from."""
        t = self.offset
        for earlier in range(r - 1, 0, -1):
            if earlier % 2:
                return (2.0 * getattr(self, 'mogGate%d' % earlier)[t]
                        * getattr(self, 'mogBefore%d' % earlier)[t])
        return self.inputbuffer[t]

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        cells = self.cells
        t = self.offset

        x, h = self._mogrify(inbuf.copy(), self._previousOutput().copy())
        self.xfinal[t] = x
        self.hfinal[t] = h

        self.gatex[t] = (dot(self.inputWeights, x)
                         + dot(self.recurrentWeights, h))
        self.ingate[t] = sigmoid(self.gatex[t][:cells])
        self.forgetgate[t] = sigmoid(self.gatex[t][cells:cells * 2])
        self.cellact[t] = tanh(self.gatex[t][cells * 2:cells * 3])
        self.outgate[t] = sigmoid(self.gatex[t][cells * 3:])

        self.state[t] = self.ingate[t] * self.cellact[t]
        if t > 0:
            self.state[t] += self.forgetgate[t] * self._previousState()

        outbuf[:] = self.outgate[t] * tanh(self.state[t])

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        cells = self.cells
        t = self.offset
        previousState = self._previousState()

        outError = outerr + self.outFuture[t]

        outgateError = (outError * tanh(self.state[t])
                        * self.outgate[t] * (1 - self.outgate[t]))
        self.stateError[t] = (outError * self.outgate[t]
                              * tanhPrime(self.state[t]))
        if not self._isLastTimestep():
            self.stateError[t] += (self.stateError[t + 1]
                                   * self.forgetgate[t + 1])

        ingateError = (self.stateError[t] * self.cellact[t]
                       * self.ingate[t] * (1 - self.ingate[t]))
        cellError = (self.stateError[t] * self.ingate[t]
                     * (1 - self.cellact[t] ** 2))
        forgetgateError = zeros(cells)
        if t > 0:
            forgetgateError = (self.stateError[t] * previousState
                               * self.forgetgate[t] * (1 - self.forgetgate[t]))

        gateError = zeros(4 * cells)
        gateError[:cells] = ingateError
        gateError[cells:cells * 2] = forgetgateError
        gateError[cells * 2:cells * 3] = cellError
        gateError[cells * 3:] = outgateError

        self.inputDerivs += outer(gateError, self.xfinal[t])
        self.recurrentDerivs += outer(gateError, self.hfinal[t])

        dx = dot(self.inputWeights.T, gateError)
        dh = dot(self.recurrentWeights.T, gateError)
        dx, dh = self._mogrifyBack(dx, dh)

        if t > 0:
            self.outFuture[t - 1] = dh
        inerr[:] = dx

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return inputIndex % self.inputSize
        if outputIndex is not None:
            return outputIndex
