"""Compare single-cell blocks against multi-cell blocks on two tasks.

Both layers are given the same number of cells, so the comparison is at equal
memory capacity and unequal parameter count -- which is the point. The two
tasks differ in one property and nothing else:

  jointly gated    -- the values arrive together and are recalled together, so
                      one shared gating decision covers all of them
  separately gated -- each value arrives at its own timestep, so the cells have
                      to be written apart, which one shared input gate cannot do

The quantity reported is the error on *held-out* sequences, not the training
error. That distinction turned out to matter more than the architectures being
compared: measured on the training set the two layers appear to differ, and
measured on held-out data they do not.

The spread across seeds is printed next to every mean, because at this scale it
is larger than the gap between the layers, and a mean without it invites a
conclusion the data does not support.

Note what that does *not* license. Seeds are paired here -- seed k gives both
layers the same sequences -- so the honest comparison is of the per-seed
differences, which is more sensitive than holding the two means apart and
asking whether their spreads overlap. Done properly, over more seeds and more
configurations than this script runs, the multi-cell block comes out slightly
behind rather than level; see the tutorial. Three seeds cannot show that, which
is why this script says only whether its own run separates the two.

Runs in a few minutes.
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
SEQUENCES = 20
EPOCHS = 80
SEEDS = 3


def jointlyGated(rng):
    """All values are shown at t=0 and asked for throughout."""
    ds = SequentialDataSet(CELLS, CELLS)
    for _ in range(SEQUENCES):
        ds.newSequence()
        values = rng.rand(CELLS)
        for t in range(LENGTH):
            ds.addSample(values if t == 0 else numpy.zeros(CELLS), values)
    return ds


def separatelyGated(rng):
    """Value i is shown at step i, so the cells must be written at different times."""
    ds = SequentialDataSet(CELLS, CELLS)
    for _ in range(SEQUENCES):
        ds.newSequence()
        values = rng.rand(CELLS)
        for t in range(LENGTH):
            shown = numpy.zeros(CELLS)
            if t < CELLS:
                shown[t] = values[t]
            ds.addSample(shown, values)
    return ds


def build(hidden):
    net = RecurrentNetwork()
    inp, out, bias = LinearLayer(CELLS), LinearLayer(CELLS), BiasUnit()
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


def heldOutError(net, ds):
    """Mean squared error on sequences the network was not trained on."""
    total, count = 0.0, 0
    for sequence in ds._provideSequences():
        net.reset()
        for sample in sequence:
            error = net.activate(sample[0]) - sample[1]
            total += float((error ** 2).sum())
            count += len(sample[1])
    return total / count


def oneRun(makeHidden, makeData, seed):
    numpy.random.seed(seed)
    rng = numpy.random.RandomState(seed)
    train, held = makeData(rng), makeData(rng)
    net = build(makeHidden())
    trainer = RPropMinusTrainer(net, dataset=train)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(EPOCHS):
            trainer.train()
    return net.paramdim, heldOutError(net, held)


def run(name, makeData):
    print("  %s" % name)
    results = {}
    for label, hidden in (('single-cell blocks', lambda: LSTMLayer(CELLS)),
                          ('multi-cell block  ', lambda: MultiCellLSTMLayer(CELLS, 1))):
        errors, params = [], None
        for seed in range(SEEDS):
            params, error = oneRun(hidden, makeData, seed)
            errors.append(error)
        mean, spread = numpy.mean(errors), numpy.std(errors, ddof=1)
        results[label] = (mean, spread, params)
        print("    %s  parameters %3d   held-out error %.5f +- %.5f"
              % (label, params, mean, spread))

    single = results['single-cell blocks']
    multi = results['multi-cell block  ']
    gap = abs(multi[0] - single[0])
    spread = max(single[1], multi[1])
    print("    -> multi-cell uses %d%% of the parameters."
          % round(100 * multi[2] / single[2]))
    if gap < spread:
        print("       The gap between them (%.5f) is smaller than the spread"
              % gap)
        print("       across seeds (%.5f), so this run does not separate them."
              % spread)
    else:
        ahead = 'multi-cell' if multi[0] < single[0] else 'single-cell'
        print("       %s is ahead by %.5f, more than the seed spread of %.5f."
              % (ahead, gap, spread))
    print()


print("Same number of cells (%d) on both sides, %d timesteps per sequence,"
      % (CELLS, LENGTH))
print("%d seeds, %d epochs of RPROP, error measured on held-out sequences.\n"
      % (SEEDS, EPOCHS))
run('Task A -- values gated jointly (arrive together, recalled together)',
    jointlyGated)
run('Task B -- values gated separately (each arrives at its own step)',
    separatelyGated)
print("Three seeds is enough to show that the gap is small relative to the")
print("noise, and not enough to measure the gap itself. The tutorial quotes a")
print("longer run: 10 seeds, 120 epochs, 30 sequences.")
