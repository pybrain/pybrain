"""LSTM with a projection layer between the cells and the recurrence.

A plain LSTM layer of c cells sends all c outputs back to its own gates, so the
recurrent weight matrix costs 4c x c and grows quadratically in the cell count.
LSTMP, from Sak et al. (2014), puts a linear projection in between: the cells
produce c values, a matrix P reduces them to r < c, and it is those r values
that go back round. The recurrent matrix then costs 4c x r, and memory can be
made large without the recurrence becoming the dominant expense.

    s_t as in LSTM, over c cells
    m_t = o_t h(s_t)          the cell outputs, c of them
    y_t = P m_t               the projected output, r of them

The layer takes 4c inputs and produces r outputs, so ``indim`` and ``outdim``
are no longer tied together the way they are elsewhere in this library. That is
the point of it, and it is also the thing to watch when wiring one up: the
recurrent connection carries r values into 4c gate inputs, which is a smaller
matrix than the same network would otherwise need.

The projection is the layer's only parameter, and it is not squashed. Sak et
al. leave it linear, and adding a nonlinearity there would make the layer
something else.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh, dot, outer

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class ProjectedLSTMLayer(NeuronLayer, ParameterContainer):
    """Long short-term memory with a linear projection on the output.

    The input is ordered as in LSTMLayer: input gate, forget gate, cell input,
    output gate -- `cells` of each.
    """

    sequential = True
    peepholes = False
    maxoffset = 0
    # declared so setArgs records them; see LSTMLayer for why that matters
    cells = 1
    projection = 1

    def __init__(self, cells, projection, peepholes=False, name=None):
        """
        :arg cells: number of memory cells
        :arg projection: size of the projected output, normally below `cells`
        :key peepholes: give the gates a weighted view of the cell state
        """
        if cells < 1 or projection < 1:
            raise ValueError("cells and projection must both be at least 1")
        self.setArgs(cells=cells, projection=projection, peepholes=peepholes)

        self.bufferlist = [
            ('ingate', cells),
            ('outgate', cells),
            ('forgetgate', cells),
            ('ingatex', cells),
            ('outgatex', cells),
            ('forgetgatex', cells),
            ('state', cells),
            ('ingateError', cells),
            ('outgateError', cells),
            ('forgetgateError', cells),
            ('stateError', cells),
            # the cell outputs before projection, which the backward pass needs
            ('cellout', cells),
        ]

        Module.__init__(self, 4 * cells, projection, name)
        peepCount = cells * 3 if peepholes else 0
        ParameterContainer.__init__(self, projection * cells + peepCount)
        self._setParameters(self.params)
        self._setDerivatives(self.derivs)

    def _split(self, flat):
        cells, projection = self.cells, self.outdim
        size = projection * cells
        matrix = flat[:size].reshape(projection, cells)
        peeps = flat[size:]
        return matrix, peeps

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        cells = self.cells
        self.projectionWeights, peeps = self._split(self.params)
        if self.peepholes:
            self.ingatePeepWeights = peeps[:cells]
            self.forgetgatePeepWeights = peeps[cells:cells * 2]
            self.outgatePeepWeights = peeps[cells * 2:]

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        cells = self.cells
        self.projectionDerivs, peeps = self._split(self.derivs)
        if self.peepholes:
            self.ingatePeepDerivs = peeps[:cells]
            self.forgetgatePeepDerivs = peeps[cells:cells * 2]
            self.outgatePeepDerivs = peeps[cells * 2:]

    def _isLastTimestep(self):
        return self.maxoffset == self.offset

    def _previousState(self):
        if self.offset == 0:
            return zeros(self.cells)
        return self.state[self.offset - 1]

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        cells = self.cells
        t = self.offset
        previous = self._previousState()

        self.ingatex[t] = inbuf[:cells]
        self.forgetgatex[t] = inbuf[cells:cells * 2]
        cellx = inbuf[cells * 2:cells * 3]
        self.outgatex[t] = inbuf[cells * 3:]

        if self.peepholes and t > 0:
            self.ingatex[t] += self.ingatePeepWeights * previous
            self.forgetgatex[t] += self.forgetgatePeepWeights * previous

        self.ingate[t] = sigmoid(self.ingatex[t])
        self.forgetgate[t] = sigmoid(self.forgetgatex[t])

        self.state[t] = self.ingate[t] * tanh(cellx)
        if t > 0:
            self.state[t] += self.forgetgate[t] * previous

        if self.peepholes:
            self.outgatex[t] += self.outgatePeepWeights * self.state[t]
        self.outgate[t] = sigmoid(self.outgatex[t])

        self.cellout[t] = self.outgate[t] * tanh(self.state[t])
        outbuf[:] = dot(self.projectionWeights, self.cellout[t])

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        cells = self.cells
        t = self.offset
        cellx = inbuf[cells * 2:cells * 3]
        previous = self._previousState()

        # through the projection first: the error the cells see is the outer
        # error mapped back, and the projection collects its own derivative
        self.projectionDerivs += outer(outerr, self.cellout[t])
        cellOutError = dot(self.projectionWeights.T, outerr)

        self.outgateError[t] = (sigmoidPrime(self.outgatex[t]) * cellOutError
                                * tanh(self.state[t]))
        self.stateError[t] = (cellOutError * self.outgate[t]
                              * tanhPrime(self.state[t]))
        if not self._isLastTimestep():
            self.stateError[t] += (self.stateError[t + 1]
                                   * self.forgetgate[t + 1])
            if self.peepholes:
                self.stateError[t] += (self.ingateError[t + 1]
                                       * self.ingatePeepWeights)
                self.stateError[t] += (self.forgetgateError[t + 1]
                                       * self.forgetgatePeepWeights)
        if self.peepholes:
            self.stateError[t] += self.outgateError[t] * self.outgatePeepWeights

        cellError = self.ingate[t] * tanhPrime(cellx) * self.stateError[t]
        if t > 0:
            self.forgetgateError[t] = (sigmoidPrime(self.forgetgatex[t])
                                       * self.stateError[t] * previous)
        self.ingateError[t] = (sigmoidPrime(self.ingatex[t])
                               * self.stateError[t] * tanh(cellx))

        if self.peepholes:
            self.outgatePeepDerivs += self.outgateError[t] * self.state[t]
            if t > 0:
                self.ingatePeepDerivs += self.ingateError[t] * previous
                self.forgetgatePeepDerivs += (self.forgetgateError[t]
                                              * previous)

        inerr[:cells] = self.ingateError[t]
        inerr[cells:cells * 2] = self.forgetgateError[t]
        inerr[cells * 2:cells * 3] = cellError
        inerr[cells * 3:] = self.outgateError[t]

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return inputIndex % self.cells
        if outputIndex is not None:
            return outputIndex
