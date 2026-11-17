"""Smoke tests: the environment and package import correctly."""

from coalescent import simulator, stats
from coalescent.simulator import Bottleneck


def test_scientific_stack_imports():
    import matplotlib
    import msprime
    import numpy
    import scipy

    assert numpy.__version__
    assert scipy.__version__
    assert matplotlib.__version__
    assert msprime.__version__


def test_package_modules_import():
    assert callable(simulator.simulate)
    assert callable(stats.tajimas_d)


def test_bottleneck_stores_parameters():
    b = Bottleneck(t_end=0.1, duration=0.05, strength=0.01)
    assert (b.t_end, b.duration, b.strength) == (0.1, 0.05, 0.01)
