# PyBrain — the Python Machine Learning Library

[![Python](https://img.shields.io/badge/python-3.10%20–%203.14-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-green)](LICENSE)

A modular machine learning library for neural networks, reinforcement learning,
unsupervised learning and black-box optimisation — 411 modules, about 39 500
lines, originally developed at IDSIA and the CogBotLab of TU Munich.

This is a fork of [pybrain/pybrain](https://github.com/pybrain/pybrain) brought
back to life on a current Python and scientific stack. The upstream sources
stopped installing some years ago: SciPy 1.12 removed the numpy aliases from
its namespace ([scipy#19067](https://github.com/scipy/scipy/pull/19067)), which
broke `from scipy import array` on 165 lines across 144 files — the library
could not be imported at all. numpy 2 removed several more names, Python 3.12
dropped `imp` and `distutils`, and the physics environments lost both packages
they depended on.

- [Status](#status)
- [Installation](#installation)
- [Quick start](#quick-start)
- [What is in it](#what-is-in-it)
- [Documentation](#documentation)
- [Physics environments](#physics-environments)
- [Gymnasium environments](#gymnasium-environments)
- [The fast cart-pole](#the-fast-cart-pole)
- [Tests](#tests)
- [Not available](#not-available)
- [Contributing](#contributing)
- [License and credits](#license-and-credits)

## Status

| | |
|---|---|
| Python | 3.10 – 3.14 |
| numpy | 1.26 – 2.5 |
| SciPy | 1.11 – 1.18 |
| Tested on | Linux x86_64, macOS x86_64 |
| Not tested | Windows, arm64 (Apple Silicon) |

408 of 411 modules import from a fresh clone, 48 tests pass, and all 203
examples in the documentation execute, across Python 3.10, 3.13 and 3.14 with
numpy 1.26–2.5 and SciPy 1.11–1.18. The three exceptions are under
[Not available](#not-available).

**Windows and arm64 are untested** — not known to fail, simply never run. The
sources carry nothing platform-specific beyond `signal.SIGKILL` in
`tools.rlgluebridge`, which is unavailable anyway, and every path goes through
`os.path.join`. Two things to expect on Windows: the C++ cart-pole needs the
Visual C++ build tools, and its build script no longer carries the mingw32
workaround it used to. On Apple Silicon the situation is better than on Intel
Macs, where MuJoCo ships no wheel at all — the physics environments were
verified in a Linux container for that reason. Reports from either platform
are welcome.

## Installation

```bash
git clone https://github.com/MarcusGrum/pybrain.git
cd pybrain
pip install -e .
```

numpy and SciPy are installed as dependencies. Optional extras, each needed
only for the part of the library that uses it:

```bash
pip install -e ".[plotting]"       # matplotlib-based plotting tools
pip install -e ".[svm]"            # support vector machines via scikit-learn
pip install -e ".[gymnasium]"      # run learners on Gymnasium environments
pip install -e ".[environments]"   # MuJoCo physics, Pillow, PyOpenGL
pip install -e ".[test]"           # pytest
```

## Quick start

```python
from pybrain.datasets import SupervisedDataSet
from pybrain.tools.shortcuts import buildNetwork
from pybrain.supervised.trainers import BackpropTrainer

data = SupervisedDataSet(2, 1)
for inputs, target in [((0, 0), (0,)), ((0, 1), (1,)),
                       ((1, 0), (1,)), ((1, 1), (0,))]:
    data.addSample(inputs, target)

net = buildNetwork(2, 6, 1, bias=True)
trainer = BackpropTrainer(net, data, learningrate=0.1, momentum=0.9)
for _ in range(600):
    trainer.train()

print(net.activate((1, 0)))        # close to 1.0
```

## What is in it

**Networks** are built from modules connected by connections, as a directed
graph — feed-forward or recurrent. Layer types include `LinearLayer`,
`SigmoidLayer`, `TanhLayer`, `SoftmaxLayer`, `ReluLayer`, `GaussianLayer` and
`MDLSTMLayer`, alongside gate, switch and multiplication modules for building
unusual topologies.

**Gated recurrent layers** come in nine variants, differing in how many gates
they spend per unit and what those gates may do: `LSTMLayer` (four gates, and
`forgetgate=False` for the 1997 cell), `CoupledLSTMLayer` (input and forget
tied), `MultiCellLSTMLayer` (cells sharing one set of gates), `GRULayer` (two
gates), `MGULayer` (one), plus `LayerNormLSTMLayer`, `ZoneoutLSTMLayer`,
`ProjectedLSTMLayer`, `PhasedLSTMLayer` and `MogrifierLSTMLayer`. Every one is
verified against numerical gradients. The tutorial `tutorial/recurrent-layers`
measures them side by side over twenty paired seeds, with the comparisons
corrected for multiplicity, and says where the measurement separates them and
where it does not.

On the memory-block question specifically — `LSTMLayer` builds blocks of a
single cell each, `MultiCellLSTMLayer` blocks whose cells share
one set of gates, as in the original 1997 formulation. Because gating is paid
for once per block rather than once per cell, a block of *S* cells costs
`3 + S` inputs instead of `4S`. At equal cell count that saves 46–55 % of the
parameters and costs a little accuracy; at equal *parameter budget* it buys
nearly twice the cells and comes out ahead — 45 % lower held-out error on 8 %
fewer parameters in the sharpest case, with roughly 44 % of the parameters
droppable before this measurement can tell the difference. The tutorial
`tutorial/lstm-blocks` gives both comparisons, the confidence intervals and
the caveats.

**Training** is by `BackpropTrainer`, `RPropMinusTrainer`, `AdamTrainer` or
`RMSPropTrainer`; the last two adapt a step size per parameter from running
moments of the gradient, which makes them usable where RProp's full-batch
assumption does not hold. See `tutorial/trainers`.

**Supervised learning** over `SupervisedDataSet`, `ClassificationDataSet`,
`SequentialDataSet`, `SequenceClassificationDataSet` and `ImportanceDataSet`,
with any of the four trainers above.

**Reinforcement learning** with `Q`, `QLambda`, `SARSA`, `NFQ`, `ENAC`,
`RWR` and `Reinforce`, over table- or network-based action values, with
environments, tasks, agents, explorers and experiments as separate pieces.
A bridge to [Gymnasium](https://gymnasium.farama.org/) opens the standard
environment collections — see [Gymnasium environments](#gymnasium-environments).

**Black-box optimisation** — 25 optimisers sharing one interface, from
`HillClimber` and `RandomSearch` through evolutionary methods (`GA`, `ES`,
memetic search, multi-objective variants) to distribution-based ones
(`CMAES`, `XNES`, `SNES`, `ExactNES`, `FEM`, `PGPE`) and `NelderMead`.
They optimise any evaluable — a network's weights or an arbitrary function.

**Support vector machines** through `SVMUnit` and `SVMTrainer`, backed by
scikit-learn, with cross-validated search over the cost and kernel width.

**Unsupervised learning**, PCA, k-means, restricted Boltzmann machines and
locality-sensitive hashing for approximate nearest neighbours.

## Documentation

The documentation lives in this repository. There is deliberately **no wiki**:
a GitHub wiki is a separate repository that is not versioned with the code, and
its examples cannot be executed. Everything below comes from one source, and
every example in it is run against the library on each build — which is how a
real bug in `LoggingAgent` was found during this modernisation.

| | | |
|---|---|---|
| [`docs/sphinx/`](docs/sphinx) | **the source** | reStructuredText — edit here |
| [`docs/html/`](docs/html) | generated | open `index.html` to browse |
| [`docs/documentation.pdf`](docs/documentation.pdf) | generated | 92 pages, printable |

The HTML and the PDF are two renderings of the same text, not alternatives to
each other; both are rebuilt whenever the source changes. Building them:

```bash
cd docs/sphinx
python -m sphinx -b html    . ../html      # HTML
python -m sphinx -b doctest . _doctest     # run all 203 examples
python -m sphinx -b latexpdf . _pdf        # PDF, needs a LaTeX toolchain
```

Worth reading first: the quickstart, then `advanced/status` for what changed in
this fork and `advanced/faq` for the questions that come up most.

## Physics environments

The CCRL gripper arm, the Johnnie walking robot and the acrobot used to run on
ODE. Both packages they needed are gone: `py-ode`, last released in 2012, and
`xode`, the parser of their scene format, which is not distributed anywhere any
more. They now run on [MuJoCo](https://mujoco.org/) under
`pybrain.rl.environments.mujoco`, with the same environment, sensor and
actuator classes as before.

```python
from pybrain.rl.environments.mujoco.instances.johnnie import JohnnieEnvironment

env = JohnnieEnvironment()         # 11 actuated joints, 22 sensor values
env.performAction([0.2] * env.indim)
```

The `.xode` scene files are unchanged and still the input; `xodeconvert`
translates them to MuJoCo's MJCF on load, and works without MuJoCo installed —
useful where MuJoCo has no wheel, such as Intel macOS.

> **Physics does not carry over numerically.** MuJoCo uses different solvers,
> contact models and integrators, so trajectories differ from the ODE original
> and any policy trained against it needs retraining. What is verified is
> stability, reproducibility, joint limits and learnability — not numeric
> equality.

## Gymnasium environments

PyBrain's learners run on [Gymnasium](https://gymnasium.farama.org/) — classic
control, Box2D, MuJoCo, Atari and the third-party environments beyond them:

```python
from pybrain.rl.environments.gymnasium import GymnasiumEnvironment, GymnasiumTask

env = GymnasiumEnvironment('CartPole-v1', seed=0)
task = GymnasiumTask(env)          # indim 2, outdim 4
```

Gymnasium's five-value `step` is reconciled with PyBrain's split between an
environment that observes and acts and a task that judges reward and episode
end. Discrete action spaces take one value per action, the largest winning;
continuous ones are clipped to their bounds. Observations are scaled where the
space states its bounds.

This replaces `tools.rlgluebridge`, which spoke a protocol with no maintained
implementations for over a decade.
`examples/rl/environments/gymnasium/cartpole_hillclimber.py` takes a network of
zero weights from 11 steps to 59 over 60 episodes.

## The fast cart-pole

`pybrain.rl.environments.cartpole.fast_version` wraps a C++ implementation that
runs roughly 45 times faster than the pure-Python task — 162 000 against 3 600
steps per second in one measurement. That matters for reinforcement learning,
where runs are millions of steps. It has to be compiled once:

```bash
pip install setuptools cython
python pybrain/rl/environments/cartpole/fast_version/cartpolecompile.py
```

A C++ compiler is required (`build-essential` on Debian and Ubuntu).

## Tests

```bash
python -m pytest
```

The suite is doctest-driven. `conftest.py` restores numpy's pre-2.0 number
formatting while it runs, so values written against numpy 1.x still hold, and
it honours the `_dependencies` convention: a test module declaring what it
needs is skipped with a reason rather than failing.

## Not available

These raise an explanatory `ImportError` rather than failing obscurely:

- `tools.rlgluebridge` — needs the RL-Glue codec, undistributed since 2012
- `rl.environments.ode` — superseded by `rl.environments.mujoco` above
- `rl.environments.cartpole.fast_version` — until compiled, see above

The `arac` acceleration bridge is optional throughout and degrades silently.

> Older material refers to `pybrain.org`. That domain no longer belongs to the
> project and serves unrelated content — do not follow such links.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and what a change
should bring with it.

## License and credits

BSD 3-Clause, see [LICENSE](LICENSE). 
This fork is updated, further developed and maintained by the 
Junior Chair of Business Information Systems, especially AI-Based Application Systems, 
Prof. Dr.-Ing. Marcus Grum, at the University of Potsdam.
PyBrain was developed originally as a
joint project between PhD students at IDSIA and at the CogBotLab of TU Munich;
[acknowledgements.txt](acknowledgements.txt) records the original credits, the
funding behind them, and the maintenance of this fork.
