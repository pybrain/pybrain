#! /usr/bin/env python3
"""Build the C++ pole-balancing extension in place.

Run it directly:

    python cartpolecompile.py

Formerly a Pyrex build. Pyrex was abandoned around 2010 and distutils was
removed from the standard library in Python 3.12, so this uses Cython and
setuptools instead. The .pyx source is unchanged: Cython still accepts the
Pyrex syntax it grew out of.
"""
__author__ = 'Tom Schaul, tom@idsia.ch and Marcus Grum'

import os
import sys

try:
    from setuptools import Extension, setup
    from Cython.Build import cythonize
except ImportError as error:
    # slim Python images no longer ship setuptools, and Cython is not a
    # runtime dependency of pybrain -- say so rather than showing a traceback
    raise SystemExit(
        "Building this extension needs setuptools, Cython and a C++ "
        "compiler (%s).\n    pip install setuptools cython" % error)

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    # build in place, wherever the script was invoked from
    os.chdir(HERE)
    sys.argv[1:] = ['build_ext', '--inplace']

    setup(
        name='cartpolewrap',
        ext_modules=cythonize(
            [Extension('cartpolewrap',
                       sources=['cartpolewrap.pyx', 'cartpole.cpp'],
                       language='c++')],
            language_level=3,
            quiet=True),
    )
    print("\nBuilt cartpolewrap in %s" % HERE)
    print("FastCartPoleTask is now importable.")


if __name__ == '__main__':
    main()
