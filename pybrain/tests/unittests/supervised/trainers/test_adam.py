"""
Tests for AdamTrainer and RMSPropTrainer.

    >>> from pybrain.supervised import AdamTrainer, RMSPropTrainer
    >>> from pybrain.supervised import BackpropTrainer, RPropMinusTrainer

Both are BackpropTrainer with a different update rule and nothing else changed:

    >>> issubclass(AdamTrainer, BackpropTrainer), issubclass(RMSPropTrainer, BackpropTrainer)
    (True, True)


The first step is the size of alpha, whatever the gradient
==========================================================

That is what the bias correction buys, and it is the property that makes Adam
insensitive to how a problem is scaled. At the first step both moments have
seen one gradient, so the correction leaves first/sqrt(second) at plus or minus
one, and the step is alpha in magnitude no matter how large or small the
gradient was.

    >>> from pybrain.auxiliary import AdaptiveMoments
    >>> from numpy import array, zeros
    >>> def firstStep(gradient, alpha=0.1):
    ...     descent = AdaptiveMoments(alpha=alpha)
    ...     descent.init(zeros(len(gradient)))
    ...     return descent(array(gradient)).round(6)
    >>> firstStep([1.0, -1.0])
    array([ 0.1, -0.1])
    >>> firstStep([1e-2, -1e6])
    array([ 0.1, -0.1])

A gradient of a hundredth and one of a million move the same distance. Plain
gradient descent would move by a hundredth of alpha and by a million times it.

The scale-freeness has a floor, and it is worth knowing where. Epsilon is added
to the root of the second moment to keep the division safe, so once the
gradient approaches epsilon it stops being negligible and the step shrinks:

    >>> firstStep([1e-6])
    array([ 0.09901])
    >>> firstStep([1e-8])
    array([ 0.05])

At a gradient of epsilon itself the step is half of alpha. That is the
intended behaviour -- it is what stops a parameter with no gradient at all from
being moved by a full step of noise -- but it does mean epsilon has to sit
below the gradients that matter.


RMSProp is Adam without the first moment
========================================

    >>> from pybrain.tools.shortcuts import buildNetwork
    >>> net = buildNetwork(2, 2, 1)
    >>> RMSPropTrainer(net, decay=0.9).descent.beta1
    0.0
    >>> AdamTrainer(net).descent.beta1
    0.9


They train
==========

XOR, which plain backpropagation at its default learning rate does not solve in
this many epochs.

    >>> import contextlib, io
    >>> from numpy import random, mean
    >>> from pybrain.datasets import SupervisedDataSet
    >>> def xor():
    ...     data = SupervisedDataSet(2, 1)
    ...     for a in (0.0, 1.0):
    ...         for b in (0.0, 1.0):
    ...             data.addSample([a, b], [float(a != b)])
    ...     return data
    >>> def finalError(make, epochs=400, seeds=3):
    ...     errors = []
    ...     for seed in range(seeds):
    ...         random.seed(seed)
    ...         net = buildNetwork(2, 4, 1, bias=True)
    ...         trainer = make(net)
    ...         trainer.setData(xor())
    ...         with contextlib.redirect_stdout(io.StringIO()):
    ...             for _ in range(epochs):
    ...                 error = trainer.train()
    ...         errors.append(error)
    ...     return mean(errors)

Adam gets there:

    >>> float(finalError(lambda n: AdamTrainer(n, alpha=0.05))) < 1e-6
    True

RMSProp improves on plain backpropagation without matching Adam:

    >>> plain = finalError(lambda n: BackpropTrainer(n))
    >>> rms = finalError(lambda n: RMSPropTrainer(n, alpha=0.01))
    >>> bool(rms < plain)
    True

The default step size is meant for larger problems than this one, and on a
four-sample task it is too cautious to finish in 400 epochs. Worth knowing
before concluding the trainer does not work:

    >>> bool(finalError(lambda n: AdamTrainer(n)) > 1e-3)
    True


It works on a recurrent network too
===================================

The update rule is independent of what produced the gradient, so
backpropagation through time is unaffected.

    >>> from pybrain.structure import LSTMLayer
    >>> from pybrain.datasets import SequentialDataSet
    >>> random.seed(0)
    >>> net = buildNetwork(1, 3, 1, hiddenclass=LSTMLayer, outputbias=False)
    >>> data = SequentialDataSet(1, 1)
    >>> for _ in range(3):
    ...     data.newSequence()
    ...     value = random.rand()
    ...     for step in range(4):
    ...         data.addSample([value if step == 0 else 0.0], [value])
    >>> trainer = AdamTrainer(net, alpha=0.05, dataset=data)
    >>> with contextlib.redirect_stdout(io.StringIO()):
    ...     first = trainer.train()
    ...     for _ in range(60):
    ...         last = trainer.train()
    >>> bool(last < first)
    True

"""
__author__ = 'Marcus Grum'

from pybrain.tests import runModuleTestSuite

if __name__ == '__main__':
    runModuleTestSuite(__import__('__main__'))
