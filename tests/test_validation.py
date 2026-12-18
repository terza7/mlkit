"""Tests of the private hyperparameter validation helpers (src/mlkit/_validation.py)."""

import fractions

import numpy as np
import pytest

from mlkit._validation import as_float_array, finite_float, positive_int


@pytest.mark.parametrize("value, expected", [
    (0, 0.0), (3, 3.0), (-2, -2.0), (0.5, 0.5), (-1e300, -1e300), (5e-324, 5e-324),
    (np.int8(4), 4.0), (np.int64(-7), -7.0), (np.uint16(9), 9.0),
    (np.float16(0.5), 0.5), (np.float32(0.25), 0.25), (np.float64(1.5), 1.5),
    (fractions.Fraction(1, 4), 0.25),
])
def test_accepts_finite_real_numbers_and_returns_a_python_float(value, expected):
    result = finite_float(value, "alpha")
    assert result == expected and type(result) is float


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"),
                                   np.nan, np.float32("inf"), np.float64("-inf")])
def test_rejects_nan_and_infinity_with_value_error(value):
    with pytest.raises(ValueError, match="alpha must be finite"):
        finite_float(value, "alpha")


@pytest.mark.parametrize("value", [
    True, False, np.True_, np.False_,          # bool is an int in Python, but never meant here
    "0.5", "", b"1", None, [0.5], (0.5,), {0.5},
    np.array(0.5), np.array([0.5]),            # arrays, even 0-d, are not scalars here
    1 + 0j, complex(1, 2), np.complex128(1),   # complex numbers have no order
    object(),
])
def test_rejects_non_real_values_with_type_error(value):
    with pytest.raises(TypeError, match="alpha must be a real number"):
        finite_float(value, "alpha")


def test_error_messages_name_the_parameter():
    with pytest.raises(ValueError, match="learning_rate"):
        finite_float(float("nan"), "learning_rate")
    with pytest.raises(TypeError, match="delta"):
        finite_float("1", "delta")


def test_largest_finite_float_is_accepted():
    largest = np.finfo(np.float64).max
    assert finite_float(largest, "x") == largest
    assert finite_float(-largest, "x") == -largest


@pytest.mark.parametrize("huge", [10 ** 400, -(10 ** 400)])
def test_integer_too_large_for_float_raises_value_error(huge):
    """float(10**400) raises OverflowError in Python; it is reported as non-finite."""
    with pytest.raises(ValueError, match="x must be finite"):
        finite_float(huge, "x")


# as_float_array -------------------------------------------------------------
@pytest.mark.parametrize("data", [
    [1, 2, 3], [[True, False]], np.arange(4, dtype=np.int8), np.arange(4, dtype=np.uint64),
    np.float32([0.5, 1.5]), 3, 2.5, np.float16(1.0), [],
])
def test_as_float_array_converts_real_data_to_float64(data):
    result = as_float_array(data)
    assert isinstance(result, np.ndarray) and result.dtype == np.float64
    np.testing.assert_array_equal(result, np.asarray(data, dtype=np.float64))


def test_as_float_array_returns_a_float64_array_unchanged():
    array = np.ones((2, 3))
    assert as_float_array(array) is array


@pytest.mark.parametrize("data", [["1.5"], [None], [1 + 2j], np.array(["2020-01-01"], dtype="datetime64[D]"),
                                  [object()], np.array([b"1"])])
def test_as_float_array_rejects_non_real_data(data):
    with pytest.raises(TypeError, match="expected real numbers, got an array of dtype"):
        as_float_array(data)


def test_as_float_array_names_the_argument_in_the_error():
    with pytest.raises(TypeError, match="expected real numbers for y_pred"):
        as_float_array(["a"], "y_pred")


def test_as_float_array_rejects_ragged_lists_with_value_error():
    with pytest.raises(ValueError):
        as_float_array([[1.0, 2.0], [3.0]])


# positive_int ---------------------------------------------------------------
@pytest.mark.parametrize("value", [1, 7, 10 ** 30, np.int8(3), np.uint64(5), np.int64(2 ** 40)])
def test_positive_int_accepts_positive_integers_and_returns_a_python_int(value):
    result = positive_int(value, "units")
    assert result == int(value) and type(result) is int


@pytest.mark.parametrize("value", [0, -1, -(10 ** 30), np.int32(0), np.int64(-5)])
def test_positive_int_rejects_zero_and_negatives_with_value_error(value):
    with pytest.raises(ValueError, match="units must be positive"):
        positive_int(value, "units")


@pytest.mark.parametrize("value", [True, False, np.True_, 3.0, np.float64(2.0), 2.5, "3", None, [3], (3,),
                                   np.array(3), np.array([3]), 3 + 0j, fractions.Fraction(3, 1)])
def test_positive_int_rejects_non_integers_with_type_error(value):
    with pytest.raises(TypeError, match="units must be an integer"):
        positive_int(value, "units")
