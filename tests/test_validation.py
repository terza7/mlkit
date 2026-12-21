"""Tests of the private hyperparameter validation helpers (src/mlkit/_validation.py)."""

import fractions

import numpy as np
import pytest

from mlkit._validation import as_float_array, class_labels, finite_float, positive_int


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


# ----------------------------------------------------------------------------
# class_labels
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("labels", [
    [0, 2, 1], np.array([0, 2, 1], dtype=np.int8), np.array([0, 2, 1], dtype=np.uint64),
    np.array([0.0, 2.0, 1.0]), np.array([0, 2, 1], dtype=np.float32), (0, 2, 1),
], ids=["list", "int8", "uint64", "float64", "float32", "tuple"])
def test_class_labels_accepts_integers_and_whole_floats(labels):
    result = class_labels(labels, 3)
    np.testing.assert_array_equal(result, [0, 2, 1])
    assert result.dtype == np.intp and result.shape == (3,)


def test_class_labels_returns_a_new_array():
    labels = np.array([0, 1], dtype=np.intp)
    result = class_labels(labels, 2)
    assert result is not labels and not np.shares_memory(result, labels)


def test_class_labels_allows_an_empty_array():
    result = class_labels(np.array([], dtype=int), 4)
    assert result.shape == (0,) and result.dtype == np.intp


def test_class_labels_boundary_values():
    np.testing.assert_array_equal(class_labels([0, 9], 10), [0, 9])
    np.testing.assert_array_equal(class_labels([0, 0], 1), [0, 0])


@pytest.mark.parametrize("labels, dtype_name", [
    ([True, False], "bool"), (["0", "1"], "<U1"), ([1 + 0j], "complex128"), ([None, 1], "object"),
], ids=["bool", "str", "complex", "object"])
def test_class_labels_rejects_non_numbers(labels, dtype_name):
    with pytest.raises(TypeError, match=f"labels must be integers, got an array of dtype {dtype_name}"):
        class_labels(labels, 3)


@pytest.mark.parametrize("labels, shape", [(1, "()"), ([[0, 1]], "\\(1, 2\\)"), ([[0], [1]], "\\(2, 1\\)")],
                         ids=["scalar", "row", "column"])
def test_class_labels_must_be_one_dimensional(labels, shape):
    with pytest.raises(ValueError, match=f"labels must have shape \\(N,\\), got {shape}"):
        class_labels(labels, 3)


@pytest.mark.parametrize("bad", [0.5, 1.000001, np.nan, np.inf, -np.inf], ids=str)
def test_class_labels_rejects_values_that_are_not_whole_numbers(bad):
    with pytest.raises(ValueError, match="labels must be whole numbers"):
        class_labels([0.0, bad], 3)


@pytest.mark.parametrize("labels, message", [
    ([0, 3], "\\[0, 3\\), got values in \\[0, 3\\]"),
    ([-1, 2], "got values in \\[-1, 2\\]"),
    ([5.0], "got values in \\[5.0, 5.0\\]"),
    (np.array([2**63], dtype=np.uint64), "labels must be in"),
], ids=["equal_to_k", "negative", "float_above", "huge_unsigned"])
def test_class_labels_must_be_in_range(labels, message):
    with pytest.raises(ValueError, match=message):
        class_labels(labels, 3)


def test_class_labels_uses_the_given_name_in_messages():
    with pytest.raises(ValueError, match="y_true must be in"):
        class_labels([7], 3, name="y_true")
    with pytest.raises(TypeError, match="y_true must be integers"):
        class_labels([True], 3, name="y_true")


@pytest.mark.parametrize("n_classes, error", [(0, ValueError), (-2, ValueError), (2.0, TypeError), (True, TypeError)])
def test_class_labels_checks_n_classes(n_classes, error):
    with pytest.raises(error, match="n_classes"):
        class_labels([0], n_classes)


def test_class_labels_does_not_modify_its_argument():
    labels = np.array([2.0, 0.0])
    labels.flags.writeable = False
    class_labels(labels, 3)
    np.testing.assert_array_equal(labels, [2.0, 0.0])


@pytest.mark.parametrize("labels", [[0, 99], [5], [0], np.array([10**6], dtype=np.uint32), [3.0, 7.0], []],
                         ids=["two", "one", "zero", "large_unsigned", "whole_floats", "empty"])
def test_class_labels_without_n_classes_has_no_upper_bound(labels):
    result = class_labels(labels, None)
    np.testing.assert_array_equal(result, np.asarray(labels, dtype=np.intp))
    assert result.dtype == np.intp


@pytest.mark.parametrize("labels, message", [
    ([-1], "labels must be non-negative, got values in \\[-1, -1\\]"),
    ([-1, 2], "labels must be non-negative, got values in \\[-1, 2\\]"),
    ([4, -3.0], "must be non-negative"),
], ids=["single", "mixed", "float"])
def test_class_labels_without_n_classes_rejects_negative_labels(labels, message):
    with pytest.raises(ValueError, match=message):
        class_labels(labels, None)


def test_class_labels_without_n_classes_keeps_every_other_check():
    with pytest.raises(TypeError, match="labels must be integers"):
        class_labels([True], None)
    with pytest.raises(ValueError, match="whole numbers"):
        class_labels([0.5], None)
    with pytest.raises(ValueError, match="shape \\(N,\\)"):
        class_labels([[0]], None)
