__author__ = 'Daan Wierstra and Tom Schaul and Marcus Grum'

from numpy import tanh, zeros

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class LSTMLayer(NeuronLayer, ParameterContainer):
    """A layer of single-cell long short-term memory blocks.

    ``LSTMLayer(n)`` is n blocks of *one* cell each, not one block of n cells:
    every cell carries its own input, forget and output gate, and the whole
    layer works elementwise. Each cell can therefore be written, kept and read
    entirely independently of the others, at the cost of a full set of gate
    weights per cell -- 4n inputs for n cells.

    For blocks whose cells share one set of gates, as in the original memory
    block, see
    :class:`~pybrain.structure.modules.lstm_multi_cell.MultiCellLSTMLayer`.

    The input consists of 4 parts, in the following order:
    - input gate
    - forget gate
    - cell input
    - output gate

    Passing ``forgetgate=False`` drops the second of those, giving the cell as
    it was first published in 1997: the state is a pure accumulator, kept
    unchanged from one timestep to the next and never decayed. The layer then
    takes 3n inputs rather than 4n, in the order input gate, cell input, output
    gate. The forget gate was added three years later by Gers, Schmidhuber and
    Cummins, who showed that on continual streams an unbounded state eventually
    saturates the squashing function and stops carrying information; the option
    is here for teaching and for comparison, not as a recommendation.
    """

    sequential = True
    peepholes = False
    maxoffset = 0
    # Two names for one setting, and the duplication is not accidental.
    # setArgs only records a keyword the class already declares, so
    # 'forgetgate' has to exist here -- but a buffer of that name is created
    # during construction and overwrites it, so the value has to be read from
    # 'hasForgetGate', which nothing else claims.
    forgetgate = True
    hasForgetGate = True

    # Transfer functions and their derivatives
    f = lambda _, x: sigmoid(x)
    fprime = lambda _, x: sigmoidPrime(x)
    g = lambda _, x: tanh(x)
    gprime = lambda _, x: tanhPrime(x)
    h = lambda _, x: tanh(x)
    hprime = lambda _, x: tanhPrime(x)


    def __init__(self, dim, peepholes = False, forgetgate = True, name = None):
        """
        :arg dim: number of cells
        :key peepholes: enable peephole connections (from state to gates)?
        :key forgetgate: include a forget gate? Without one the state is never
            decayed, which is the 1997 formulation. """
        # 'forgetgate' goes into argdict under its constructor name, but the
        # flag itself has to live elsewhere: a buffer of that name is created
        # below and would overwrite it.
        self.setArgs(dim = dim, peepholes = peepholes, forgetgate = forgetgate)
        self.hasForgetGate = forgetgate

        # Internal buffers, created dynamically:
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
        ]

        Module.__init__(self, (4 if forgetgate else 3) * dim, dim, name)
        if self.peepholes:
            # a forget gate that does not exist needs no view of the state
            ParameterContainer.__init__(self, dim * (3 if forgetgate else 2))
            self._setParameters(self.params)
            self._setDerivatives(self.derivs)


    def _setParameters(self, p, owner = None):
        ParameterContainer._setParameters(self, p, owner)
        dim = self.outdim
        self.ingatePeepWeights = self.params[:dim]
        if self.hasForgetGate:
            self.forgetgatePeepWeights = self.params[dim:dim*2]
            self.outgatePeepWeights = self.params[dim*2:]
        else:
            self.outgatePeepWeights = self.params[dim:]

    def _setDerivatives(self, d, owner = None):
        ParameterContainer._setDerivatives(self, d, owner)
        dim = self.outdim
        self.ingatePeepDerivs = self.derivs[:dim]
        if self.hasForgetGate:
            self.forgetgatePeepDerivs = self.derivs[dim:dim*2]
            self.outgatePeepDerivs = self.derivs[dim*2:]
        else:
            self.outgatePeepDerivs = self.derivs[dim:]


    def _isLastTimestep(self):
        """Tell wether the current offset is the maximum offset."""
        return self.maxoffset == self.offset

    def _cellInput(self, inbuf):
        """The cell input, which sits after the gates that are present."""
        dim = self.outdim
        return inbuf[dim*2:dim*3] if self.hasForgetGate else inbuf[dim:dim*2]

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)

        dim = self.outdim
        # slicing the input buffer into its parts
        try:
            self.ingatex[self.offset] = inbuf[:dim]
        except IndexError:
            raise str((self.offset, self.ingatex.shape))

        cellx = self._cellInput(inbuf)
        if self.hasForgetGate:
            self.forgetgatex[self.offset] = inbuf[dim:dim*2]
            self.outgatex[self.offset] = inbuf[dim*3:]
        else:
            self.outgatex[self.offset] = inbuf[dim*2:]

        # peephole treatment
        if self.peepholes and self.offset > 0:
            self.ingatex[self.offset] += self.ingatePeepWeights * self.state[self.offset-1]
            if self.hasForgetGate:
                self.forgetgatex[self.offset] += self.forgetgatePeepWeights * self.state[self.offset-1]

        self.ingate[self.offset] = self.f(self.ingatex[self.offset])
        if self.hasForgetGate:
            self.forgetgate[self.offset] = self.f(self.forgetgatex[self.offset])

        self.state[self.offset] = self.ingate[self.offset] * self.g(cellx)
        if self.offset > 0:
            if self.hasForgetGate:
                self.state[self.offset] += self.forgetgate[self.offset] * self.state[self.offset-1]
            else:
                # no gate means nothing decays: a plain error carousel
                self.state[self.offset] += self.state[self.offset-1]

        if self.peepholes:
            self.outgatex[self.offset] += self.outgatePeepWeights * self.state[self.offset]
        self.outgate[self.offset] = self.f(self.outgatex[self.offset])

        outbuf[:] = self.outgate[self.offset] * self.h(self.state[self.offset])

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        dim = self.outdim
        cellx = self._cellInput(inbuf)

        self.outgateError[self.offset] = self.fprime(self.outgatex[self.offset]) * outerr * self.h(self.state[self.offset])
        self.stateError[self.offset] = outerr * self.outgate[self.offset] * self.hprime(self.state[self.offset])
        if not self._isLastTimestep():
            if self.hasForgetGate:
                self.stateError[self.offset] += self.stateError[self.offset+1] * self.forgetgate[self.offset+1]
            else:
                # the state passes straight through, so does its error
                self.stateError[self.offset] += self.stateError[self.offset+1]
            if self.peepholes:
                self.stateError[self.offset] += self.ingateError[self.offset+1] * self.ingatePeepWeights
                if self.hasForgetGate:
                    self.stateError[self.offset] += self.forgetgateError[self.offset+1] * self.forgetgatePeepWeights
        if self.peepholes:
            self.stateError[self.offset] += self.outgateError[self.offset] * self.outgatePeepWeights
        cellError = self.ingate[self.offset] * self.gprime(cellx) * self.stateError[self.offset]
        if self.hasForgetGate and self.offset > 0:
            self.forgetgateError[self.offset] = self.fprime(self.forgetgatex[self.offset]) * self.stateError[self.offset] * self.state[self.offset-1]

        self.ingateError[self.offset] = self.fprime(self.ingatex[self.offset]) * self.stateError[self.offset] * self.g(cellx)

        # compute derivatives
        if self.peepholes:
            self.outgatePeepDerivs += self.outgateError[self.offset] * self.state[self.offset]
            if self.offset > 0:
                self.ingatePeepDerivs += self.ingateError[self.offset] * self.state[self.offset-1]
                if self.hasForgetGate:
                    self.forgetgatePeepDerivs += self.forgetgateError[self.offset] * self.state[self.offset-1]

        inerr[:dim] = self.ingateError[self.offset]
        if self.hasForgetGate:
            inerr[dim:dim*2] = self.forgetgateError[self.offset]
            inerr[dim*2:dim*3] = cellError
            inerr[dim*3:] = self.outgateError[self.offset]
        else:
            inerr[dim:dim*2] = cellError
            inerr[dim*2:] = self.outgateError[self.offset]

    def whichNeuron(self, inputIndex = None, outputIndex = None):
        if inputIndex != None:
            return inputIndex % self.dim
        if outputIndex != None:
            return outputIndex
