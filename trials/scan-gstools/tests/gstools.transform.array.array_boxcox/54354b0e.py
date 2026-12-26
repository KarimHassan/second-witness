import numpy as np
import pytest

from gstools.transform.array import array_boxcox


def test_default_parameters_add_one():
    field = np.array([-0.5, 0.0, 2.0])
    # lmbda=1, shift=0: (1*y + 1)^(1/1) = y + 1
    expected = np.array([0.5, 1.0, 3.0])  # -0.5+1, 0+1, 2+1
    np.testing.assert_allclose(array_boxcox(field), expected)


@pytest.mark.parametrize(
    "lmbda, field, expected",
    [
        # sqrt(2*0+1)=1, sqrt(2*1.5+1)=2, sqrt(2*4+1)=3
        (2.0, [0.0, 1.5, 4.0], [1.0, 2.0, 3.0]),
        # (0.5*-1+1)^2=0.25, (0.5*0+1)^2=1, (0.5*2+1)^2=4
        (0.5, [-1.0, 0.0, 2.0], [0.25, 1.0, 4.0]),
        # (-1*-1+1)^-1=0.5, (-1*0+1)^-1=1, (-1*0.5+1)^-1=2
        (-1.0, [-1.0, 0.0, 0.5], [0.5, 1.0, 2.0]),
        # (-0.5*-2+1)^-2=0.25, (-0.5*0+1)^-2=1, (-0.5*1+1)^-2=4
        (-0.5, [-2.0, 0.0, 1.0], [0.25, 1.0, 4.0]),
    ],
)
def test_inverse_boxcox_nonzero_lambda(lmbda, field, expected):
    result = array_boxcox(np.array(field), lmbda=lmbda)
    np.testing.assert_allclose(result, np.array(expected))


def test_lambda_zero_is_lognormal():
    field = np.array([-2.0, 0.0, 1.0, 3.0])
    # log-normal transformation: exp(y)
    expected = np.array([np.exp(-2.0), 1.0, np.e, np.exp(3.0)])
    np.testing.assert_allclose(array_boxcox(field, lmbda=0), expected)


@pytest.mark.parametrize("lmbda", [-0.5, 0.0, 0.3, 1.0, 2.0])
def test_forward_boxcox_recovers_normal_values(lmbda):
    field = np.linspace(-0.4, 1.2, 17)
    result = array_boxcox(field, lmbda=lmbda)
    if lmbda == 0:
        recovered = np.log(result)  # forward transform for lmbda=0
    else:
        recovered = (result**lmbda - 1.0) / lmbda  # forward Box-Cox
    np.testing.assert_allclose(recovered, field, atol=1e-12)


@pytest.mark.parametrize(
    "lmbda, shift, field, expected",
    [
        # field is shifted first: (0+2)+1=3, (1+2)+1=4
        (1.0, 2.0, [0.0, 1.0], [3.0, 4.0]),
        # sqrt(2*(0+1.5)+1)=2, sqrt(2*(2.5+1.5)+1)=3
        (2.0, 1.5, [0.0, 2.5], [2.0, 3.0]),
        # (0.5*(1-1)+1)^2=1, (0.5*(3-1)+1)^2=4
        (0.5, -1.0, [1.0, 3.0], [1.0, 4.0]),
    ],
)
def test_shift_is_applied_to_field_before_transformation(
    lmbda, shift, field, expected
):
    result = array_boxcox(np.array(field), lmbda=lmbda, shift=shift)
    np.testing.assert_allclose(result, np.array(expected))


def test_shift_with_lambda_zero():
    field = np.array([-1.0, 0.0, 1.0])
    # exp(-1+1)=1, exp(0+1)=e, exp(1+1)=e^2
    expected = np.array([1.0, np.e, np.e**2])
    result = array_boxcox(field, lmbda=0, shift=1.0)
    np.testing.assert_allclose(result, expected)


def test_two_dimensional_field_is_transformed_elementwise():
    field = np.array([[0.0, 1.5], [4.0, 7.5]])
    # sqrt(2*y+1): sqrt(1)=1, sqrt(4)=2, sqrt(9)=3, sqrt(16)=4
    expected = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = array_boxcox(field, lmbda=2)
    assert result.shape == field.shape
    np.testing.assert_allclose(result, expected)


# LOOKS WRONG: "shift: the field will be shifted by that value before transformation", I would expect the inverse two-parameter Box-Cox to subtract shift after inverting, (lmbda*y+1)^(1/lmbda) - shift, because Box-Cox shifts the original data, not the normal values (the shift tests follow the stated wording).

# NOT SETTLED: normal values are unbounded but lmbda*(field+shift)+1 can be negative for lmbda != 0; should such points become NaN, be clipped to a limit, or raise an error?
