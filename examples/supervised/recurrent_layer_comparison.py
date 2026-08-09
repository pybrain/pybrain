"""Set the library's recurrent layers against each other on one task.

The point is not to crown a winner. It is that the layers differ in how many
gates they spend per unit -- four for an LSTM cell, three for a GRU or a
coupled-gate cell, two for a minimal gated unit -- and the useful question is
what each gate is buying on a given problem.

Every layer is given the same number of units, so the comparison is at equal
memory and unequal parameter count, and the parameter count is printed beside
the error. The task is the recall problem from the memory-block tutorial: a few
values arrive at the first timestep and have to be reproduced throughout.

Error is measured on held-out sequences. Measuring on the training set answers
a different question and, on this task, gives a different ordering.

Runs in a few minutes.
"""
__author__ = 'Marcus Grum'

import contextlib
import io

import numpy

from pybrain.datasets import SequentialDataSet
from pybrain.structure import (LSTMLayer, CoupledLSTMLayer, MultiCellLSTMLayer,
                               GRULayer, MGULayer, LayerNormLSTMLayer,
                               ProjectedLSTMLayer, ZoneoutLSTMLayer,
                               LinearLayer, FullConnection, RecurrentNetwork,
                               BiasUnit)
from pybrain.supervised import RPropMinusTrainer

UNITS = 4
WIDTH = 3
LENGTH = 8
SEQUENCES = 20
EPOCHS = 80
SEEDS = 3


def recallTask(rng):
    """Show WIDTH values at t=0, ask for them at every step."""
    ds = SequentialDataSet(WIDTH, WIDTH)
    for _ in range(SEQUENCES):
        ds.newSequence()
        values = rng.rand(WIDTH)
        for t in range(LENGTH):
            ds.addSample(values if t == 0 else numpy.zeros(WIDTH), values)
    return ds


def build(hidden):
    net = RecurrentNetwork()
    inp, out, bias = LinearLayer(WIDTH), LinearLayer(WIDTH), BiasUnit()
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


def heldOutError(net, ds, layer=None):
    if layer is not None and hasattr(layer, 'training'):
        layer.training = False        # zoneout must not sample while measuring
    total, count = 0.0, 0
    for sequence in ds._provideSequences():
        net.reset()
        for sample in sequence:
            error = net.activate(sample[0]) - sample[1]
            total += float((error ** 2).sum())
            count += len(sample[1])
    if layer is not None and hasattr(layer, 'training'):
        layer.training = True
    return total / count


def evaluate(makeHidden):
    errors, params = [], None
    for seed in range(SEEDS):
        numpy.random.seed(seed)
        rng = numpy.random.RandomState(seed)
        train, held = recallTask(rng), recallTask(rng)
        hidden = makeHidden()
        net = build(hidden)
        params = net.paramdim
        trainer = RPropMinusTrainer(net, dataset=train)
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(EPOCHS):
                trainer.train()
        errors.append(heldOutError(net, held, hidden))
    return params, numpy.mean(errors), numpy.std(errors, ddof=1)


LAYERS = [
    ('LSTM, 4 gates/unit', lambda: LSTMLayer(UNITS)),
    ('LSTM without forget', lambda: LSTMLayer(UNITS, forgetgate=False)),
    ('Coupled gates (CIFG)', lambda: CoupledLSTMLayer(UNITS)),
    ('One multi-cell block', lambda: MultiCellLSTMLayer(UNITS, 1)),
    ('Layer-normalised LSTM', lambda: LayerNormLSTMLayer(UNITS)),
    ('Zoneout LSTM', lambda: ZoneoutLSTMLayer(UNITS)),
    ('Projected LSTM (4->2)', lambda: ProjectedLSTMLayer(UNITS, 2)),
    ('GRU, 2 gates/unit', lambda: GRULayer(UNITS)),
    ('MGU, 1 gate/unit', lambda: MGULayer(UNITS)),
]


print("Recall task: %d values shown at t=0, asked for over %d steps."
      % (WIDTH, LENGTH))
print("%d units in every layer, %d seeds, %d epochs of RPROP, held-out error.\n"
      % (UNITS, SEEDS, EPOCHS))
print("  %-24s %8s   %s" % ('layer', 'params', 'held-out error'))
print("  " + "-" * 56)
for name, make in LAYERS:
    params, mean, spread = evaluate(make)
    print("  %-24s %8d   %.5f +- %.5f" % (name, params, mean, spread))
print()
print("Three seeds is enough to see the parameter counts, which are exact, and")
print("not enough to rank the errors. Nine layers means eight comparisons")
print("against the reference, and at three unpaired seeds the winner of that")
print("field is mostly whichever one got the friendliest initialisation --")
print("an earlier version of the tutorial learnt this the hard way. The")
print("figures it quotes come from twenty paired seeds with the comparisons")
print("corrected for multiplicity; this script shows the shape, not the")
print("ranking.")
