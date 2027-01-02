"""Test for PERT distribution."""
import numpy
import pytest
import chaospy


@pytest.mark.parametrize("gamma", [4, 8])
def test_pert_mean_and_mode(gamma):
    """Assert that an asymmetric PERT has the requested mean and mode."""
    lower, mode, upper = 0, 1, 10
    distribution = chaospy.PERT(lower, mode, upper, gamma=gamma)

    mean = (lower + gamma * mode + upper) / (gamma + 2)
    assert numpy.isclose(distribution.mom(1), mean)

    xloc = numpy.linspace(lower, upper, 1001)
    assert numpy.isclose(xloc[numpy.argmax(distribution.pdf(xloc))], mode)
