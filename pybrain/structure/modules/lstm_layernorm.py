"""LSTM with layer normalisation inside the timestep.

Batch normalisation is awkward in a recurrent network: the statistics depend on
the batch, and a recurrent layer sees a different distribution at every
timestep. Layer normalisation, of Ba et al. (2016), sidesteps that by
normalising across the units of a layer instead of across a batch, which makes
it a per-timestep, per-example operation and therefore usable here.

Five vectors are normalised: the four gate pre-activations and the cell state
before it is squashed for output.

    z_hat = (z - mean(z)) / sqrt(var(z) + eps)
    LN(z) = gain * z_hat + bias

with gain and bias learnt per unit, per normalised vector -- 10 parameters per
cell in total.

Two deliberate departures
-------------------------

Ba et al. normalise the input contribution and the recurrent contribution
separately, before they are added. This layer receives them already summed --
that is how every gate-input layer in PyBrain works -- and normalises the sum.
The difference is real but small, and separating them would require the layer
to own its recurrent weights, which is a larger change than the normalisation
is worth.

Peepholes are not offered. The literature on layer-normalised LSTM does not use
them, and the interaction between a peephole reading the raw state and a
normalisation rescaling it is not something this library should invent.
"""
__author__ = 'Marcus Grum'

from numpy import zeros, tanh, sqrt

from pybrain.structure.modules.neuronlayer import NeuronLayer
from pybrain.structure.modules.module import Module
from pybrain.structure.parametercontainer import ParameterContainer
from pybrain.tools.functions import sigmoid, sigmoidPrime, tanhPrime

EPSILON = 1e-5

#: the five normalised vectors, in the order their parameters are laid out
NORMS = ('ingate', 'forgetgate', 'cell', 'outgate', 'state')


class LayerNormLSTMLayer(NeuronLayer, ParameterContainer):
    """Long short-term memory with layer normalisation.

    The input is ordered as in LSTMLayer: input gate, forget gate, cell input,
    output gate.
    """

    sequential = True
    maxoffset = 0

    def __init__(self, dim, name=None):
        """
        :arg dim: number of cells
        """
        if dim < 1:
            raise ValueError("dim must be at least 1")
        self.setArgs(dim=dim)

        self.bufferlist = [
            ('ingate', dim),
            ('outgate', dim),
            ('forgetgate', dim),
            ('ingatex', dim),
            ('outgatex', dim),
            ('forgetgatex', dim),
            ('cellx', dim),
            ('state', dim),
            ('normedstate', dim),
            ('ingateError', dim),
            ('outgateError', dim),
            ('forgetgateError', dim),
            ('stateError', dim),
        ]
        # the normalised vectors and their inverse standard deviations have to
        # be kept per timestep: the backward pass needs exactly the values the
        # forward pass produced
        for name_ in NORMS:
            self.bufferlist.append((name_ + 'Hat', dim))
            self.bufferlist.append((name_ + 'Invstd', 1))

        Module.__init__(self, 4 * dim, dim, name)
        ParameterContainer.__init__(self, len(NORMS) * 2 * dim)
        self._setParameters(self.params)
        self._setDerivatives(self.derivs)

    def _slices(self, flat):
        dim = self.outdim
        out = {}
        for index, name_ in enumerate(NORMS):
            base = index * 2 * dim
            out[name_] = (flat[base:base + dim], flat[base + dim:base + 2 * dim])
        return out

    def _setParameters(self, p, owner=None):
        ParameterContainer._setParameters(self, p, owner)
        self.norm = self._slices(self.params)

    def _setDerivatives(self, d, owner=None):
        ParameterContainer._setDerivatives(self, d, owner)
        self.normDerivs = self._slices(self.derivs)

    def _isLastTimestep(self):
        return self.maxoffset == self.offset

    def _previousState(self):
        if self.offset == 0:
            return zeros(self.outdim)
        return self.state[self.offset - 1]

    def _normalise(self, name_, z):
        """Normalise, scale and shift, keeping what the backward pass needs."""
        t = self.offset
        centred = z - z.mean()
        invstd = 1.0 / sqrt((centred ** 2).mean() + EPSILON)
        hat = centred * invstd
        getattr(self, name_ + 'Hat')[t] = hat
        getattr(self, name_ + 'Invstd')[t] = invstd
        gain, bias = self.norm[name_]
        return gain * hat + bias

    def _normaliseBack(self, name_, dy):
        """Push an error back through the normalisation and collect gain/bias."""
        t = self.offset
        hat = getattr(self, name_ + 'Hat')[t]
        invstd = float(getattr(self, name_ + 'Invstd')[t][0])
        gain, _bias = self.norm[name_]
        gainDeriv, biasDeriv = self.normDerivs[name_]
        gainDeriv += dy * hat
        biasDeriv += dy
        dhat = dy * gain
        return invstd * (dhat - dhat.mean() - hat * (dhat * hat).mean())

    def _forwardImplementation(self, inbuf, outbuf):
        self.maxoffset = max(self.offset + 1, self.maxoffset)
        dim = self.outdim
        t = self.offset
        previous = self._previousState()

        self.ingatex[t] = inbuf[:dim]
        self.forgetgatex[t] = inbuf[dim:dim * 2]
        self.cellx[t] = inbuf[dim * 2:dim * 3]
        self.outgatex[t] = inbuf[dim * 3:]

        self.ingate[t] = sigmoid(self._normalise('ingate', self.ingatex[t]))
        self.forgetgate[t] = sigmoid(self._normalise('forgetgate',
                                                     self.forgetgatex[t]))
        cell = tanh(self._normalise('cell', self.cellx[t]))

        self.state[t] = self.ingate[t] * cell
        if t > 0:
            self.state[t] += self.forgetgate[t] * previous

        self.outgate[t] = sigmoid(self._normalise('outgate', self.outgatex[t]))
        self.normedstate[t] = self._normalise('state', self.state[t])
        outbuf[:] = self.outgate[t] * tanh(self.normedstate[t])

    def _backwardImplementation(self, outerr, inerr, outbuf, inbuf):
        dim = self.outdim
        t = self.offset
        previous = self._previousState()
        cell = tanh(self.cellHat[t] * self.norm['cell'][0] + self.norm['cell'][1])

        # output gate: through its own normalisation
        outgateGrad = (sigmoidPrime(self.outgateHat[t] * self.norm['outgate'][0]
                                    + self.norm['outgate'][1])
                       * outerr * tanh(self.normedstate[t]))
        self.outgateError[t] = self._normaliseBack('outgate', outgateGrad)

        # state: the output path goes through the state normalisation, the
        # recurrent path does not -- it carries the raw state forward
        normedGrad = (outerr * self.outgate[t]
                      * tanhPrime(self.normedstate[t]))
        self.stateError[t] = self._normaliseBack('state', normedGrad)
        if not self._isLastTimestep():
            self.stateError[t] += (self.stateError[t + 1]
                                   * self.forgetgate[t + 1])

        cellGrad = (self.ingate[t] * self.stateError[t]
                    * (1.0 - cell ** 2))
        inerr[dim * 2:dim * 3] = self._normaliseBack('cell', cellGrad)

        ingateGrad = (sigmoidPrime(self.ingateHat[t] * self.norm['ingate'][0]
                                   + self.norm['ingate'][1])
                      * self.stateError[t] * cell)
        self.ingateError[t] = self._normaliseBack('ingate', ingateGrad)

        if t > 0:
            forgetGrad = (sigmoidPrime(self.forgetgateHat[t]
                                       * self.norm['forgetgate'][0]
                                       + self.norm['forgetgate'][1])
                          * self.stateError[t] * previous)
            self.forgetgateError[t] = self._normaliseBack('forgetgate',
                                                          forgetGrad)

        inerr[:dim] = self.ingateError[t]
        inerr[dim:dim * 2] = self.forgetgateError[t]
        inerr[dim * 3:] = self.outgateError[t]

    def whichNeuron(self, inputIndex=None, outputIndex=None):
        if inputIndex is not None:
            return inputIndex % self.dim
        if outputIndex is not None:
            return outputIndex
