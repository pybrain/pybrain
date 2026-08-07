"""Pytest configuration shared by the whole test suite.

Most of PyBrain's tests are doctests written against numpy 1.x, so they expect
`6.0` and `True` where numpy 2 now reprs `np.float64(6.0)` and `np.True_`, and
`array([ 0.,  3.])` where numpy now drops the padding. Restoring the legacy
formatting keeps roughly 75 expected values correct instead of rewriting them,
and keeps the suite runnable on both the old and the new stack.

"1.13" rather than a later mode because these doctests were written in that
era; measured against the suite it passes 32 tests where "1.25" passes 25.
"""
import random

import numpy
import pytest


def _restore_legacy_repr():
    """numpy 2 changed scalar and array repr; put the old formatting back."""
    if int(numpy.__version__.split(".")[0]) >= 2:
        numpy.set_printoptions(legacy="1.13")


_restore_legacy_repr()


@pytest.fixture(autouse=True)
def _deterministic_rng():
    """Seed both RNGs so stochastic doctests do not flap between runs."""
    numpy.random.seed(42)
    random.seed(42)
