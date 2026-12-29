"""Tests for the Normal distribution."""
import pytest
import chaospy


@pytest.mark.parametrize("sigma", [-1, 0, float("nan")])
def test_normal_rejects_non_positive_sigma(sigma):
    """A non-positive standard deviation is not a valid Normal scale."""
    with pytest.raises(AssertionError, match=r"scale > 0"):
        chaospy.Normal(0, sigma)


def test_shift_scale_rejects_negative_scale():
    """The scale check applies to shift-scale distributions in general."""
    with pytest.raises(AssertionError, match=r"scale > 0"):
        chaospy.Laplace(sigma=-1)


def test_normal_rejects_negative_conditional_sigma():
    """A distribution-valued sigma is checked once it is resolved."""
    sigma = chaospy.Uniform(-2, -1)
    joint = chaospy.J(sigma, chaospy.Normal(0, sigma))
    with pytest.raises(AssertionError, match=r"scale > 0"):
        joint.pdf([-1.5, 0])
