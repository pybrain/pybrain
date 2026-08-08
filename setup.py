#! /usr/bin/env python3
# -*- coding: utf-8 -*-


__author__ = 'Justin S Bayer, bayer.justin@googlemail.com and Marcus Grum'


from setuptools import setup, find_packages


setup(
    name="PyBrain",
    version="0.3.3",
    description="PyBrain is the Swiss army knife for neural networking.",
    license="BSD",
    keywords="Neural Networks Machine Learning",
    url="https://github.com/MarcusGrum/pybrain",
    packages=find_packages(exclude=['examples', 'docs']),
    include_package_data=True,
    test_suite='pybrain.tests.runtests.make_test_suite',
    package_data={'pybrain': ['rl/environments/ode/models/*.xode']},
    python_requires=">=3.10",
    # numpy is imported directly, not only through scipy. The lower bounds are
    # where the current sources are verified to run; numpy 2.x and scipy 1.18
    # are what they are actually tested against.
    install_requires=["numpy>=1.26", "scipy>=1.11"],
    extras_require={
        "plotting": ["matplotlib>=3.8"],
        "svm": ["scikit-learn>=1.3"],
        "gymnasium": ["gymnasium>=1.0"],
        "environments": ["mujoco>=3.0", "pillow>=10.0", "PyOpenGL>=3.1"],
        "test": ["pytest>=7.0"],
    },
)