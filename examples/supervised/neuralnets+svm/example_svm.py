#!/usr/bin/env python3
""" Example script for SVM classification using PyBrain and scikit-learn.

Run it from the repository root::

    python -m examples.supervised.neuralnets+svm.example_svm

Needs scikit-learn and matplotlib::

    pip install -e ".[plotting]" scikit-learn
"""
__author__ = "Martin Felder and Marcus Grum"

import logging
from os.path import join

import numpy
import pylab as p

from pybrain.datasets import ClassificationDataSet          # noqa: F401
from pybrain.utilities import percentError

from pybrain.structure.modules.svmunit import SVMUnit
from pybrain.supervised.trainers.svmtrainer import SVMTrainer

from .datasets import generateClassificationData, plotData, generateGridData

logging.basicConfig(level=logging.INFO, filename=join('.', 'testrun.log'),
                    format='%(asctime)s %(levelname)s %(message)s')
logging.getLogger('').addHandler(logging.StreamHandler())


# load the training and test data sets
trndata = generateClassificationData(20, nClasses=2)
tstdata = generateClassificationData(100, nClasses=2)

# initialize the SVM module and a corresponding trainer
svm = SVMUnit()
trainer = SVMTrainer(svm, trndata)

# train with fixed meta-parameters
log2C = 0.   # degree of slack
log2g = 1.1  # width of RBF kernels
trainer.train(log2C=log2C, log2g=log2g)
# alternatively, search them by cross-validation:
##trainer.train(search=True)

# pass data sets through the SVM to get performance
trnresult = percentError(svm.activateOnDataset(trndata), trndata['target'])
tstresult = percentError(svm.activateOnDataset(tstdata), tstdata['target'])
print("sigma: %7g,  C: %7g,  train error: %5.2f%%,  test error: %5.2f%%"
      % (2.0 ** log2g, 2.0 ** log2C, trnresult, tstresult))

# generate a grid dataset
griddat, X, Y = generateGridData(x=[-4, 8, 0.1], y=[-2, 3, 0.1])

# pass the grid through the SVM, but this time get the raw distance
# from the boundary, not the class
Z = svm.activateOnDataset(griddat, values=True)

# scikit-learn's decision_function gives an array per sample -- one column for
# a two-class problem, one per class pair beyond that. LIBSVM used to return a
# dictionary here, which is why older copies of this script index into one.
Z = numpy.array([numpy.ravel(z)[0] for z in Z]).reshape(X.shape)

# make a 2d plot of training data with a decision value contour overlay
fig = p.figure()
plotData(trndata)
p.contourf(X, Y, Z)
p.show()
