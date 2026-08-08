"""Phased LSTM: a cell that is only open part of the time.

Ordinary recurrent layers update at every timestep, which forces irregularly
sampled or multi-rate signals onto a single clock. Neil et al. (2016) give each
cell a rhythm instead: a time gate opens for a short window of a learnt cycle
and the cell is updated only while it is open. Cells with different periods
then cover different timescales, and between openings the state is held exactly
rather than decayed.

    phi = ((time - shift) mod tau) / tau
    k   = 2 phi / r_on                if phi < r_on / 2      (opening)
          2 - 2 phi / r_on            if phi < r_on          (closing)
          leak * phi                  otherwise              (closed)

    c_t = k c~_t + (1 - k) c_{t-1}
    h_t = k h~_t + (1 - k) h_{t-1}

with c~ and h~ the ordinary LSTM update. The period tau and the offset shift
are learnt, one of each per cell; r_on and the leak are fixed, as in the paper.

Where the time comes from
-------------------------

The layer needs a clock, and the alternative to inventing one was to extend
every dataset class in the library with timestamps. It takes the time as an
extra input instead:

    ``indim`` is 4 * dim + 1, and the last input is the current time.

Feed it from a bias unit for a regular clock, or from an input unit carrying
the real timestamp for an irregular one. That keeps the change inside this
layer, at the cost of the caller having to wire one extra line. It also means
``buildNetwork`` cannot construct one, since it assumes 4 * dim.

Peepholes are not offered here. The time gate is what this layer is for, and
the two together would make the gradient harder to check than the combination
is worth.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh, exp, floor, where

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime


class PhasedLSTMLayer(NeuronLayer, ParameterContainer):
    """Long short-term memory with a rhythmic time gate.

    The input is ordered as in LSTMLayer -- input gate, forget gate, cell
    input, output gate -- with the current time appended as one further value.
    """

    sequential = True
    maxoffset = 0
    onRatio = 0.05
    leak = 0.001

    def __init__(self, dim, onRatio=0.05, leak=0.001, name=None):
        """
        :arg dim: number of cells
        :key onRatio: fraction of each cycle the gate is open
        :key leak: how much passes while the gate is shut
        """
        if dim < 1:
            raise ValueError("dim must be at least 1")
        if not 0.0 < onRatio <= 1.0:
            raise ValueError("onRatio must be in (0, 1]")
        self.setArgs(dim=dim, onRatio=onRatio, leak=leak)

        self.bufferlist = [
            ('ingate', dim),
            ('forgetgate', dim),
            ('outgate', dim),
            ('ingatex', dim),
            ('forgetgatex', dim),
            ('outgatex', dim),
            ('state', dim),
            ('statePre', dim),      # the state the cell would have had
            ('outPre', dim),        # the output it would have produced
            ('timegate', dim),
            ('phase', dim),
            ('stateError', dim),
            # holding the output between openings is a recurrent path with no
            # connection to carry its error
            ('outFuture', dim),
        ]

        Module.__init__(self, 4 * dim + 1, dim, name)
        # tau is held as its logarithm so that it cannot be perturbed negative
        ParameterContainer.__init__(self, 2 * dim)
        self._setParameters(self.params)
        self._setDerivatives(self.derivs)

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        dim = self.outdim
        self.logTau = self.params[:dim]
        self.shift = self.params[dim:]

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        dim = self.outdim
        self.logTauDerivs = self.derivs[:dim]
        self.shiftDerivs = self.derivs[dim:]

    def _isLastTimestep(self):
        return self.maxoffset == self.offset

    def _previousState(self):
        if self.offset == 0:
            return zeros(self.outdim)
        return self.state[self.offset - 1]

    def _previousOutput(self):
        if self.offset == 0:
            return zeros(self.outdim)
        return self.outputbuffer[self.offset - 1]

    def _openness(self, phase):
        """How far open the gate is, and how that changes with the phase."""
        ratio = self.onRatio
        rising = phase < ratio / 2.0
        falling = (phase >= ratio / 2.0) & (phase < ratio)
        gate = where(rising, 2.0 * phase / ratio,
                     where(falling, 2.0 - 2.0 * phase / ratio,
                           self.leak * phase))
        slope = where(rising, 2.0 / ratio,
                      where(falling, -2.0 / ratio, self.leak))
        return gate, slope

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        dim = self.outdim
        t = self.offset
        previousState = self._previousState()
        previousOutput = self._previousOutput()
        time = inbuf[-1]

        tau = exp(self.logTau)
        cycles = (time - self.shift) / tau
        self.phase[t] = cycles - floor(cycles)
        self.timegate[t], _slope = self._openness(self.phase[t])

        self.ingatex[t] = inbuf[:dim]
        self.forgetgatex[t] = inbuf[dim:dim * 2]
        cellx = inbuf[dim * 2:dim * 3]
        self.outgatex[t] = inbuf[dim * 3:dim * 4]

        self.ingate[t] = sigmoid(self.ingatex[t])
        self.forgetgate[t] = sigmoid(self.forgetgatex[t])
        self.outgate[t] = sigmoid(self.outgatex[t])

        self.statePre[t] = self.ingate[t] * tanh(cellx)
        if t > 0:
            self.statePre[t] += self.forgetgate[t] * previousState
        gate = self.timegate[t]
        self.state[t] = gate * self.statePre[t] + (1 - gate) * previousState

        self.outPre[t] = self.outgate[t] * tanh(self.state[t])
        outbuf[:] = gate * self.outPre[t] + (1 - gate) * previousOutput

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        dim = self.outdim
        t = self.offset
        cellx = inbuf[dim * 2:dim * 3]
        time = inbuf[-1]
        previousState = self._previousState()
        previousOutput = self._previousOutput()
        gate = self.timegate[t]

        outError = outerr + self.outFuture[t]

        outgateError = (sigmoidPrime(self.outgatex[t]) * outError * gate
                        * tanh(self.state[t]))
        self.stateError[t] = (outError * gate * self.outgate[t]
                              * tanhPrime(self.state[t]))
        if not self._isLastTimestep():
            nextGate = self.timegate[t + 1]
            # the state reaches the next step both through the forget gate on
            # the fraction that was updated and untouched on the fraction held
            self.stateError[t] += (self.stateError[t + 1]
                                   * (nextGate * self.forgetgate[t + 1]
                                      + 1 - nextGate))

        # the ordinary gates only see the fraction the time gate let through
        openedError = self.stateError[t] * gate
        cellError = self.ingate[t] * tanhPrime(cellx) * openedError
        ingateError = (sigmoidPrime(self.ingatex[t]) * openedError
                       * tanh(cellx))
        forgetgateError = zeros(dim)
        if t > 0:
            forgetgateError = (sigmoidPrime(self.forgetgatex[t]) * openedError
                               * previousState)

        # the time gate appears in both the state and the output update
        gateError = (self.stateError[t] * (self.statePre[t] - previousState)
                     + outError * (self.outPre[t] - previousOutput))
        _open, slope = self._openness(self.phase[t])
        phaseError = gateError * slope

        tau = exp(self.logTau)
        # phi = (time - shift)/tau - floor(...), and the floor contributes
        # nothing to the derivative anywhere it is defined
        self.logTauDerivs += phaseError * (-(time - self.shift) / tau)
        self.shiftDerivs += phaseError * (-1.0 / tau)

        if t > 0:
            self.outFuture[t - 1] = outError * (1 - gate)

        inerr[:dim] = ingateError
        inerr[dim:dim * 2] = forgetgateError
        inerr[dim * 2:dim * 3] = cellError
        inerr[dim * 3:dim * 4] = outgateError
        # The time input is usually a constant clock, but nothing stops a
        # learnable connection from feeding it, and then its error has to be
        # right: the phase depends on the time as 1/tau per cell.
        inerr[-1] = (phaseError / tau).sum()

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return min(inputIndex % self.dim, self.dim - 1)
        if outputIndex is not None:
            return outputIndex
