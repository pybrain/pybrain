"""Compare single-cell blocks against multi-cell blocks on two tasks.

The claim under test is not "one is better" but "each wins where its gating
matches the task". Two tasks are therefore run:

  jointly gated   -- S values arrive together and are recalled together, so
                     one shared gating decision covers all of them
  separately gated-- each of the S values arrives at its own time and is
                     recalled at its own time, so the cells need to be gated
                     apart

Both models get the same number of cells, so the comparison is at equal memory
capacity and unequal parameter count -- which is the point.
"""
__author__ = 'Marcus Grum'
import contextlib
import io

import numpy

from pybrain.datasets import SequentialDataSet
from pybrain.structure import (LSTMLayer, MultiCellLSTMLayer, LinearLayer,
                               FullConnection, RecurrentNetwork, BiasUnit)
from pybrain.supervised import RPropMinusTrainer

CELLS = 3
LENGTH = 8


def jointlyGated(sequences=30):
    """All S values are shown at t=0 and asked for at the last step."""
    ds = SequentialDataSet(CELLS, CELLS)
    for _ in range(sequences):
        ds.newSequence()
        values = numpy.random.rand(CELLS)
        for t in range(LENGTH):
            shown = values if t == 0 else numpy.zeros(CELLS)
            ds.addSample(shown, values)
    return ds


def separatelyGated(sequences=30):
    """Value i is shown at step i, so the cells must be gated at different times."""
    ds = SequentialDataSet(CELLS, CELLS)
    for _ in range(sequences):
        ds.newSequence()
        values = numpy.random.rand(CELLS)
        for t in range(LENGTH):
            shown = numpy.zeros(CELLS)
            if t < CELLS:
                shown[t] = values[t]
            ds.addSample(shown, values)
    return ds


def build(hidden, indim, outdim):
    net = RecurrentNetwork()
    inp, out, bias = LinearLayer(indim), LinearLayer(outdim), BiasUnit()
    net.addInputModule(inp)
    net.addModule(hidden)
    net.addModule(bias)
    net.addOutputModule(out)
    net.addConnection(FullConnection(inp, hidden))
    net.addConnection(FullConnection(bias, hidden))
    net.addConnection(FullConnection(hidden, out))
    net.addRecurrentConnection(FullConnection(hidden, hidden))
    net.sortModules()
    return net


def train(net, ds, epochs=120):
    trainer = RPropMinusTrainer(net, dataset=ds)
    with contextlib.redirect_stdout(io.StringIO()):
        errors = [trainer.train() for _ in range(epochs)]
    return errors


def run(name, makeData, repeats=3):
    print("  %s" % name)
    results = {}
    for label, hidden in (('single-cell blocks', lambda: LSTMLayer(CELLS)),
                          ('multi-cell block  ', lambda: MultiCellLSTMLayer(CELLS, 1))):
        finals, params = [], None
        for seed in range(repeats):
            numpy.random.seed(seed)
            ds = makeData()
            net = build(hidden(), CELLS, CELLS)
            params = net.paramdim
            finals.append(train(net, ds)[-1])
        results[label] = (numpy.mean(finals), params)
        print("    %s  parameters %3d   final error %.5f"
              % (label, params, numpy.mean(finals)))
    a = results['single-cell blocks']
    b = results['multi-cell block  ']
    print("    -> multi-cell uses %d%% of the parameters and reaches %.2fx the error"
          % (round(100 * b[1] / a[1]), b[0] / a[0]))
    print()


print("Same number of cells (%d) on both sides, %d timesteps per sequence.\n" % (CELLS, LENGTH))
run('Task A -- values gated jointly (arrive together, recalled together)', jointlyGated)
run('Task B -- values gated separately (each arrives at its own step)', separatelyGated)
