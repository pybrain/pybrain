"""Memory blocks holding several cells behind one shared set of gates.

The difference to :class:`~pybrain.structure.modules.lstm.LSTMLayer` is what
"block" means. ``LSTMLayer(n)`` builds n *single-cell* blocks side by side:
every cell carries its own input, forget and output gate, and nothing is
shared. ``MultiCellLSTMLayer(cells, blocks)`` builds blocks of `cells` cells
each, where the cells of one block share one input gate, one forget gate and
one output gate -- the memory block of the original formulation.

That changes both the parameter count and what the layer can express. Per
block, gating costs one set of weights instead of `cells` sets, so a block of
S cells needs 3 + S inputs where S single-cell blocks need 4S. In exchange the
cells of a block can no longer be gated apart: they are written, kept and read
together, and only their cell inputs differ. Where the quantities a model has
to remember belong together -- read at the same time, forgotten at the same
time -- that is the cheaper and the more pointed representation. Where they do
not, single-cell blocks remain the more flexible choice.

Setting ``cells=1`` reproduces LSTMLayer exactly, which is what the tests use
to pin the two against each other.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh, ravel

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime
from pybrain.structure.moduleslice import ModuleSlice


class MultiCellLSTMLayer(NeuronLayer, ParameterContainer):
    """Long short-term memory blocks of several cells behind shared gates.

    The input is ordered by role rather than by block, matching LSTMLayer:
    first the `blocks` input-gate inputs, then the forget-gate inputs, then the
    ``blocks * cells`` cell inputs, then the output-gate inputs.
    """

    peepholes = False
    cells = 1
    blocks = 1
    maxoffset = 0

    def __init__(self, cells, blocks=1, peepholes=False, name=None):
        """
        :arg cells: number of cells sharing one set of gates
        :key blocks: number of such blocks in this layer
        :key peepholes: give the gates a weighted view of the cell states
        """
        if cells < 1 or blocks < 1:
            raise ValueError("cells and blocks must both be at least 1")
        self.setArgs(cells=cells, blocks=blocks, peepholes=peepholes)

        # gate buffers hold one value per block, state buffers one per cell
        gateSize = blocks
        stateSize = blocks * cells
        self.bufferlist = [
            ('ingate', gateSize),
            ('outgate', gateSize),
            ('forgetgate', gateSize),
            ('ingatex', gateSize),
            ('outgatex', gateSize),
            ('forgetgatex', gateSize),
            ('state', stateSize),
            ('ingateError', gateSize),
            ('outgateError', gateSize),
            ('forgetgateError', gateSize),
            ('stateError', stateSize),
        ]

        Module.__init__(self, blocks * (3 + cells), stateSize, name)
        # a peephole weight per cell per gate: the gate sees every state in its
        # own block, and sums what it sees
        if self.peepholes:
            ParameterContainer.__init__(self, stateSize * 3)
            self._setParameters(self.params)
            self._setDerivatives(self.derivs)

        # transfer functions, named as in LSTMLayer so the two read alike
        self.f = sigmoid
        self.fprime = sigmoidPrime
        self.g = lambda x: tanh(x)
        self.gprime = tanhPrime
        self.h = self.g
        self.hprime = self.gprime

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        size = self.blocks * self.cells
        self.ingatePeepWeights = self.params[:size]
        self.forgetgatePeepWeights = self.params[size:size * 2]
        self.outgatePeepWeights = self.params[size * 2:]

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        size = self.blocks * self.cells
        self.ingatePeepDerivs = self.derivs[:size]
        self.forgetgatePeepDerivs = self.derivs[size:size * 2]
        self.outgatePeepDerivs = self.derivs[size * 2:]

    def _isLastTimestep(self):
        return self.maxoffset == self.offset

    # ------------------------------------------------------------- internals

    def _blocked(self, flat):
        """View a per-cell vector as (blocks, cells)."""
        return flat.reshape(self.blocks, self.cells)

    def _perBlockSum(self, perCell):
        """Sum a per-cell quantity within each block.

        This is where a shared gate differs from one gate per cell: the gate
        acts on every cell of its block, so its error is the sum of what each
        of those cells sends back.
        """
        return self._blocked(perCell).sum(axis=1)

    # -------------------------------------------------------------- forward

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        blocks, cells = self.blocks, self.cells
        t = self.offset

        self.ingatex[t] = inbuf[:blocks]
        self.forgetgatex[t] = inbuf[blocks:blocks * 2]
        cellx = inbuf[blocks * 2:blocks * 2 + blocks * cells]
        self.outgatex[t] = inbuf[blocks * 2 + blocks * cells:]

        if self.peepholes and t > 0:
            self.ingatex[t] += self._perBlockSum(
                self.ingatePeepWeights * self.state[t - 1])
            self.forgetgatex[t] += self._perBlockSum(
                self.forgetgatePeepWeights * self.state[t - 1])

        self.ingate[t] = self.f(self.ingatex[t])
        self.forgetgate[t] = self.f(self.forgetgatex[t])

        # one gate value per block, applied to every cell of that block
        gatedInput = self._blocked(self.g(cellx)) * self.ingate[t][:, None]
        state = gatedInput
        if t > 0:
            state = state + self._blocked(self.state[t - 1]) * self.forgetgate[t][:, None]
        self.state[t] = ravel(state)

        if self.peepholes:
            self.outgatex[t] += self._perBlockSum(
                self.outgatePeepWeights * self.state[t])
        self.outgate[t] = self.f(self.outgatex[t])

        outbuf[:] = ravel(self._blocked(self.h(self.state[t])) * self.outgate[t][:, None])

    # ------------------------------------------------------------- backward

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        blocks, cells = self.blocks, self.cells
        t = self.offset
        cellx = inbuf[blocks * 2:blocks * 2 + blocks * cells]

        # the output gate serves every cell of its block, so its error sums
        # over them -- the same holds for the other two gates below
        self.outgateError[t] = self.fprime(self.outgatex[t]) * self._perBlockSum(
            outerr * self.h(self.state[t]))

        stateErr = (self._blocked(outerr) * self.outgate[t][:, None]
                    * self._blocked(self.hprime(self.state[t])))
        stateErr = ravel(stateErr)

        if not self._isLastTimestep():
            stateErr = stateErr + ravel(
                self._blocked(self.stateError[t + 1]) * self.forgetgate[t + 1][:, None])
            if self.peepholes:
                stateErr = stateErr + ravel(
                    self._blocked(self.ingatePeepWeights) * self.ingateError[t + 1][:, None])
                stateErr = stateErr + ravel(
                    self._blocked(self.forgetgatePeepWeights) * self.forgetgateError[t + 1][:, None])
        if self.peepholes:
            stateErr = stateErr + ravel(
                self._blocked(self.outgatePeepWeights) * self.outgateError[t][:, None])
        self.stateError[t] = stateErr

        cellError = ravel(self._blocked(self.gprime(cellx)) * self.ingate[t][:, None]) \
            * self.stateError[t]

        if t > 0:
            self.forgetgateError[t] = self.fprime(self.forgetgatex[t]) * self._perBlockSum(
                self.stateError[t] * self.state[t - 1])

        self.ingateError[t] = self.fprime(self.ingatex[t]) * self._perBlockSum(
            self.stateError[t] * self.g(cellx))

        if self.peepholes:
            self.outgatePeepDerivs += ravel(
                self._blocked(self.state[t]) * self.outgateError[t][:, None])
            if t > 0:
                self.ingatePeepDerivs += ravel(
                    self._blocked(self.state[t - 1]) * self.ingateError[t][:, None])
                self.forgetgatePeepDerivs += ravel(
                    self._blocked(self.state[t - 1]) * self.forgetgateError[t][:, None])

        inerr[:blocks] = self.ingateError[t]
        inerr[blocks:blocks * 2] = self.forgetgateError[t]
        inerr[blocks * 2:blocks * 2 + blocks * cells] = cellError
        inerr[blocks * 2 + blocks * cells:] = self.outgateError[t]

    # ---------------------------------------------------------------- slices

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            gateInputs = self.blocks * 2
            cellInputs = self.blocks * self.cells
            if inputIndex < gateInputs:
                return (inputIndex % self.blocks) * self.cells
            if inputIndex < gateInputs + cellInputs:
                return inputIndex - gateInputs
            return ((inputIndex - gateInputs - cellInputs) % self.blocks) * self.cells
        if outputIndex is not None:
            return outputIndex

    def meatSlice(self):
        """The cell inputs, without the gates."""
        return ModuleSlice(self,
                           inSliceFrom=self.blocks * 2,
                           inSliceTo=self.blocks * 2 + self.blocks * self.cells)

    def inSlice(self):
        return ModuleSlice(self, inSliceTo=self.blocks)

    def forgetSlice(self):
        return ModuleSlice(self, inSliceFrom=self.blocks,
                           inSliceTo=self.blocks * 2)

    def outSlice(self):
        return ModuleSlice(self,
                           inSliceFrom=self.blocks * 2 + self.blocks * self.cells)
