"""Pytest configuration shared by the whole test suite.

Most of PyBrain's tests are doctests written against numpy 1.x, so they expect
`6.0` and `True` where numpy 2 now reprs `np.float64(6.0)` and `np.True_`, and
`array([ 0.,  3.])` where numpy now drops the padding. Restoring the legacy
formatting keeps roughly 75 expected values correct instead of rewriting them,
and keeps the suite runnable on both the old and the new stack.

"1.13" rather than a later mode because these doctests were written in that
era; measured against the suite it passes 32 tests where "1.25" passes 25.
"""

__author__ = 'Marcus Grum'
import importlib.util
import random

import numpy
import pytest


def _missingDependencies(module):
    """Dependencies a test module declares but the interpreter cannot import.

    pybrain/tests/runtests.py has always looked for a module-level
    `_dependencies` list; this teaches pytest the same convention.
    """
    names = getattr(module, "_dependencies", []) or []
    return [n for n in names if importlib.util.find_spec(n) is None]


def pytest_collection_modifyitems(items):
    for item in items:
        module = getattr(getattr(item, "parent", None), "obj", None)
        missing = _missingDependencies(module) if module is not None else []
        if missing:
            item.add_marker(pytest.mark.skip(
                reason="needs %s, which is not installed" % ", ".join(missing)))


# Unconditional: numpy 1.14 already changed the array formatting and numpy 2
# the scalar repr, and every numpy since 1.14 accepts "1.13" here. Guarding on
# the major version would leave the suite red on numpy 1.x.
numpy.set_printoptions(legacy="1.13")


@pytest.fixture(autouse=True)
def _deterministic_rng():
    """Seed both RNGs so stochastic doctests do not flap between runs."""
    numpy.random.seed(42)
    random.seed(42)
