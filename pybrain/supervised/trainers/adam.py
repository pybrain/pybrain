"""Adam and RMSProp, the adaptive step-size trainers.

What the library had before this: BackpropTrainer, which is plain stochastic
gradient descent with momentum and a decaying learning rate, and
RPropMinusTrainer, which ignores the gradient's magnitude entirely and adapts a
step width per parameter from the sign alone. RProp is a full-batch method and
does not tolerate the noise of small batches; plain backprop needs its learning
rate chosen for the problem.

Adam sits between them. It keeps a running mean of the gradient and a running
mean of its square, and takes a step proportional to the first divided by the
root of the second, so the effective step size is scale-free per parameter
while the direction still uses the gradient's magnitude rather than only its
sign. That makes it usable on minibatches, where RProp is not, and far less
sensitive to the learning rate than plain backprop.

Both classes here change only how the accumulated gradient becomes a parameter
update. Everything else -- the forward pass, backpropagation through time, the
dataset handling -- is BackpropTrainer's, unchanged. RPropMinusTrainer already
established that shape; these follow it.
"""
__author__ = 'Marcus Grum'

from pybrain.auxiliary import AdaptiveMoments
from pybrain.supervised.trainers import BackpropTrainer


class AdamTrainer(BackpropTrainer):
    """Train a module by Adam (Kingma and Ba, 2015)."""

    def __init__(self, module, alpha=0.001, beta1=0.9, beta2=0.999,
                 epsilon=1e-8, **kwargs):
        """
        :arg module: the module whose parameters should be trained
        :key alpha: step size (0.001)
        :key beta1: decay of the running gradient mean (0.9)
        :key beta2: decay of the running mean of the squared gradient (0.999)
        :key epsilon: guards the division by the second moment (1e-8)
        """
        BackpropTrainer.__init__(self, module, **kwargs)
        self.descent = AdaptiveMoments(alpha=alpha, beta1=beta1, beta2=beta2,
                                       epsilon=epsilon)
        self.descent.init(module.params)


class RMSPropTrainer(BackpropTrainer):
    """Train a module by RMSProp.

    Adam without the first moment: the step follows the raw gradient, scaled by
    the root of its running mean square. Cheaper by one running vector, and
    without the smoothing that the gradient mean provides.
    """

    def __init__(self, module, alpha=0.001, decay=0.9, epsilon=1e-8, **kwargs):
        """
        :arg module: the module whose parameters should be trained
        :key alpha: step size (0.001)
        :key decay: decay of the running mean of the squared gradient (0.9)
        :key epsilon: guards the division (1e-8)
        """
        BackpropTrainer.__init__(self, module, **kwargs)
        self.descent = AdaptiveMoments(alpha=alpha, beta1=0.0, beta2=decay,
                                       epsilon=epsilon)
        self.descent.init(module.params)
