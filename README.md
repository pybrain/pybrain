# PyBrain — the Python Machine Learning Library

A fork of [pybrain/pybrain](https://github.com/pybrain/pybrain) brought back to
life on a current Python and scientific stack.

The upstream sources stopped installing some years ago. SciPy 1.12 removed the
numpy aliases from its namespace ([scipy#19067](https://github.com/scipy/scipy/pull/19067)),
which broke `from scipy import array` on 165 lines across 144 files — the
library could not even be imported. numpy 2 removed more, Python 3.12 dropped
`imp` and `distutils`, and several physics dependencies stopped existing
altogether.

## Status

| | |
|---|---|
| Python | 3.10 – 3.14 |
| numpy | 1.26 – 2.5 |
| SciPy | 1.11 – 1.18 |
| Verified on | Ubuntu 22.04 / 24.04 / 26.04, macOS |

374 of 379 modules import; 37 tests pass on every combination above. The five
exceptions are listed under [Not available](#not-available).

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[plotting]"       # matplotlib-based tools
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

## Physics environments

The ODE environments — the CCRL gripper arm, the Johnnie walking robot and the
acrobot — depended on two packages that no longer exist: `py-ode` (last
released 2012) and `xode`, the parser of its scene format, which is not
distributed anywhere any more.

They now run on [MuJoCo](https://mujoco.org/) under
`pybrain.rl.environments.mujoco`, with the same environment, sensor and
actuator classes as before. The `.xode` scene files are still the input:
`xodeconvert` translates them to MuJoCo's MJCF on load.

```python
from pybrain.rl.environments.mujoco.instances.johnnie import JohnnieEnvironment

env = JohnnieEnvironment()         # 11 actuated joints, 22 sensor values
env.performAction([0.2] * env.indim)
```

Physics does not carry over numerically. MuJoCo uses different solvers, contact
models and integrators, so trajectories differ from the ODE original and
policies trained against it need retraining. What is verified is stability,
reproducibility, joint limits and learnability, not numeric equality.

`xodeconvert` works without MuJoCo installed, which is useful where MuJoCo has
no wheel — Intel macOS, for one.

## The fast cart-pole

`pybrain.rl.environments.cartpole.fast_version` wraps a C++ implementation that
runs roughly 45 times faster than the pure-Python task. It has to be compiled
once:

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
formatting for its duration, so the expected values written against numpy 1.x
still hold.

## Not available

These modules raise an explanatory `ImportError` rather than failing obscurely:

- `structure.modules.svmunit`, `supervised.trainers.svmtrainer` — need the old
  LIBSVM Python bindings
- `tools.rlgluebridge` — needs the RL-Glue codec, undistributed since 2012
- `rl.environments.ode` — superseded by `rl.environments.mujoco` above
- `rl.environments.cartpole.fast_version` — until compiled, see above

The `arac` acceleration bridge is optional throughout and degrades silently.

## Documentation

The upstream website is gone; the domain now serves unrelated content, so do
not follow old `pybrain.org` links. The documentation that shipped with the
sources is still here:

- `docs/documentation.pdf`
- `docs/html/`
- `docs/tutorials/`
- `examples/`

## License

BSD, see [LICENSE](LICENSE). Credits for the original work are in
[acknowledgements.txt](acknowledgements.txt).
