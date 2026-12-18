"""Tests of the finite-difference helpers in tests/gradcheck.py.

`numerical_gradient` is checked against exact gradients with
``np.testing.assert_allclose`` (not with `relative_error`, so a bug in one
helper cannot hide a bug in the other).
"""

import numpy as np
import pytest

from gradcheck import (
    check_activation_gradient, check_loss_gradient, check_parameter_gradient, numerical_gradient,
    relative_error,
)
from mlkit.losses import MSE, Loss
from mlkit.parameter import Parameter
from mlkit.neural_network.activations import Activation, Tanh


# ============================ numerical_gradient ============================
def quadratic_form_case(seed):
    """f(x) = v^T M v with v = x.ravel(): couples all elements; grad = (M + M^T) v."""
    matrix = np.random.default_rng(seed).normal(size=(24, 24))

    def function(x):
        v = np.ravel(x)
        return v @ matrix[: v.size, : v.size] @ v

    def gradient(x):
        v = np.ravel(x)
        block = matrix[: v.size, : v.size]
        return ((block + block.T) @ v).reshape(np.shape(x))

    return function, gradient


QUADRATIC_FORM, QUADRATIC_FORM_GRADIENT = quadratic_form_case(seed=123)

KNOWN_FUNCTIONS = [
    pytest.param(lambda x: np.sum(x ** 2), lambda x: 2 * x, id="sum_of_squares"),
    pytest.param(lambda x: np.sum(x ** 3), lambda x: 3 * x ** 2, id="sum_of_cubes"),
    pytest.param(lambda x: np.sum(np.sin(x)), np.cos, id="sum_of_sines"),
    pytest.param(lambda x: np.sum(np.exp(x)), np.exp, id="sum_of_exponentials"),
    pytest.param(lambda x: np.sum(x) ** 2, lambda x: 2 * np.sum(x) * np.ones_like(x),
                 id="square_of_sum"),
    pytest.param(QUADRATIC_FORM, QUADRATIC_FORM_GRADIENT, id="quadratic_form"),
]
SHAPES = [(), (1,), (5,), (3, 4), (2, 3, 2)]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("function, exact_gradient", KNOWN_FUNCTIONS)
def test_matches_exact_gradient(function, exact_gradient, shape, seed):
    point = np.random.default_rng(seed).normal(size=shape)
    np.testing.assert_allclose(
        numerical_gradient(function, point), exact_gradient(point), rtol=1e-7, atol=1e-8
    )


def test_two_dimensional_input_perturbs_single_elements_not_rows():
    """Regression: iterating with enumerate() shifts whole rows ([[6, 6], [14, 14]])."""
    gradient = numerical_gradient(lambda x: np.sum(x ** 2), [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(gradient, [[2.0, 4.0], [6.0, 8.0]], rtol=1e-9)


def test_integer_input_is_converted_to_float_before_perturbing():
    """Regression: in an int array 1 - 1e-5 is truncated to 0, giving 50000."""
    gradient = numerical_gradient(lambda x: np.sum(x ** 2), np.array([1, 2, 3]))
    np.testing.assert_allclose(gradient, [2.0, 4.0, 6.0], rtol=1e-9)


def test_result_is_new_float64_array_with_input_shape():
    point = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    gradient = numerical_gradient(lambda x: np.sum(x), point)
    assert gradient.shape == (2, 3) and gradient.dtype == np.float64
    assert not np.shares_memory(gradient, point)


def test_nested_lists_are_accepted():
    gradient = numerical_gradient(lambda x: np.sum(x ** 2), [[1.0], [-2.0]])
    np.testing.assert_allclose(gradient, [[2.0], [-4.0]], rtol=1e-9)


def test_zero_dimensional_input():
    gradient = numerical_gradient(lambda x: x ** 2, 3.0)
    assert gradient.shape == ()
    assert gradient == pytest.approx(6.0, rel=1e-9, abs=0.0)


def test_empty_input_gives_empty_gradient_without_calling_the_function():
    calls = []
    gradient = numerical_gradient(lambda x: calls.append(1) or 0.0, np.zeros((0, 3)))
    assert gradient.shape == (0, 3) and calls == []


def test_does_not_modify_the_callers_array():
    point = np.array([[0.5, -1.0], [2.0, 3.0]])
    original = point.copy()
    numerical_gradient(lambda x: np.sum(x ** 3), point)
    np.testing.assert_array_equal(point, original)


def test_each_evaluation_moves_exactly_one_element_by_plus_or_minus_epsilon():
    """Also proves that every element is restored before the next one is moved."""
    point = np.array([[0.5, -1.0, 2.0], [3.0, 0.0, -0.25]])
    epsilon = 1e-3
    evaluated_points = []

    def recording_function(x):
        evaluated_points.append(np.array(x))  # copy: x is reused between calls
        return 0.0

    numerical_gradient(recording_function, point, epsilon)

    assert len(evaluated_points) == 2 * point.size
    for call, evaluated in enumerate(evaluated_points):
        index = np.unravel_index(call // 2, point.shape)
        sign = 1.0 if call % 2 == 0 else -1.0
        expected = point.copy()
        expected[index] += sign * epsilon
        np.testing.assert_array_equal(evaluated, expected)


def test_function_receives_float64_array_with_input_shape():
    received = []
    numerical_gradient(lambda x: received.append((x.shape, x.dtype)) or 0.0, [[1, 2]])
    assert received == [((1, 2), np.float64)] * 4


def test_function_that_modifies_its_argument_raises():
    def modifying_function(x):
        x[...] = 0.0  # in-place modification would corrupt later evaluations
        return 0.0

    with pytest.raises(ValueError):
        numerical_gradient(modifying_function, [1.0, 2.0])


@pytest.mark.parametrize("epsilon", [1e-2, 1e-3])
def test_truncation_error_of_a_cubic_is_exactly_epsilon_squared(epsilon):
    """For f = x^3: ((x+e)^3 - (x-e)^3) / 2e = 3x^2 + e^2 exactly (f''' = 6)."""
    point = np.array([0.5, -1.0, 1.5])
    gradient = numerical_gradient(lambda x: np.sum(x ** 3), point, epsilon)
    np.testing.assert_allclose(gradient - 3 * point ** 2, epsilon ** 2, rtol=1e-6)


def test_error_is_second_order_in_epsilon():
    point = np.array([0.3, -0.8, 1.1])
    exact = np.cos(point)
    error = lambda eps: np.max(np.abs(numerical_gradient(lambda x: np.sum(np.sin(x)), point, eps) - exact))
    ratio = error(1e-2) / error(1e-3)  # O(eps^2): ten times smaller eps, ~100 times smaller error
    assert 90 < ratio < 110


def test_too_small_epsilon_is_dominated_by_rounding_error():
    """Total error ~ eps^2 + u/eps: eps = 1e-12 is far worse than the default."""
    point = np.array([0.3, -0.8, 1.1])
    exact = np.cos(point)
    function = lambda x: np.sum(np.sin(x))
    error_default = np.max(np.abs(numerical_gradient(function, point) - exact))
    error_tiny = np.max(np.abs(numerical_gradient(function, point, 1e-12) - exact))
    assert error_default < 1e-9
    assert error_tiny > 100 * error_default


@pytest.mark.parametrize("bad_epsilon", [0.0, -1e-5, float("nan"), float("inf"), float("-inf")])
def test_rejects_non_positive_or_non_finite_epsilon(bad_epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        numerical_gradient(lambda x: np.sum(x), [1.0], bad_epsilon)


@pytest.mark.parametrize("non_scalar", [
    lambda x: x,                          # forgot the reduction
    lambda x: np.array([np.sum(x)]),      # shape (1,) is still not a scalar
    lambda x: np.zeros((1, 1)),
])
def test_rejects_function_returning_non_scalar(non_scalar):
    with pytest.raises(ValueError, match="scalar"):
        numerical_gradient(non_scalar, [1.0, 2.0])


@pytest.mark.parametrize("scalar", [
    lambda x: float(np.sum(x)),           # Python float
    lambda x: np.sum(x),                  # NumPy scalar
    lambda x: np.array(np.sum(x)),        # 0-d array
])
def test_accepts_every_kind_of_scalar(scalar):
    gradient = numerical_gradient(scalar, [1.0, 2.0])
    np.testing.assert_allclose(gradient, [1.0, 1.0], rtol=1e-9)


def test_constant_python_int_gives_zero_gradient():
    np.testing.assert_array_equal(numerical_gradient(lambda x: 7, [1.0, 2.0]), [0.0, 0.0])


def test_nan_in_the_function_value_propagates_without_warning():
    gradient = numerical_gradient(lambda x: np.sum(x), [1.0, np.nan])
    assert np.all(np.isnan(gradient))


# ============================== relative_error ==============================
def test_identical_gradients_give_exactly_zero():
    gradient = np.array([[1.0, -2.0], [3.0, 0.5]])
    error = relative_error(gradient, gradient.copy())
    assert error == 0.0 and type(error) is float


def test_two_zero_gradients_give_zero_not_nan():
    assert relative_error(np.zeros(3), np.zeros(3)) == 0.0


@pytest.mark.parametrize("analytic, numerical, expected", [
    ([3.0, 4.0], [0.0, 0.0], 1.0),                    # one gradient is zero
    ([1.0, 0.0], [0.0, 1.0], np.sqrt(2.0) / 2.0),     # orthogonal, equal norms
    ([1.0, 2.0], [-2.0, -4.0], 1.0),                  # opposite directions
    ([1.0, 2.0], [1.0, 2.1], 0.1 / (np.sqrt(5.0) + np.sqrt(5.41))),
    ([[3.0], [4.0]], [[3.0], [4.0]], 0.0),
])
def test_known_values(analytic, numerical, expected):
    assert relative_error(analytic, numerical) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_is_bounded_by_zero_and_one():
    rng = np.random.default_rng(0)
    for _ in range(200):
        error = relative_error(rng.normal(size=5), rng.normal(size=5) * rng.uniform(0, 10))
        assert 0.0 <= error <= 1.0


def test_is_symmetric():
    rng = np.random.default_rng(1)
    first, second = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
    assert relative_error(first, second) == pytest.approx(relative_error(second, first), rel=1e-15, abs=0.0)


@pytest.mark.parametrize("factor", [1e-3, 1e3])
def test_is_invariant_to_scaling_both_gradients(factor):
    rng = np.random.default_rng(2)
    first, second = rng.normal(size=6), rng.normal(size=6)
    assert relative_error(factor * first, factor * second) == pytest.approx(
        relative_error(first, second), rel=1e-12
    )


def test_treats_arrays_of_any_shape_as_one_vector():
    rng = np.random.default_rng(3)
    first, second = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 3, 4))
    assert relative_error(first, second) == pytest.approx(
        relative_error(first.ravel(), second.ravel()), rel=1e-14
    )


def test_does_not_blow_up_when_some_components_are_zero():
    """An element-wise |a - n| / |a| would divide by zero here."""
    error = relative_error([0.0, 1.0, 2.0], [1e-10, 1.0, 2.0])
    assert error < 1e-10


def test_flags_a_one_percent_error_and_accepts_rounding_noise():
    gradient = np.random.default_rng(4).normal(size=10)
    assert relative_error(gradient, 1.01 * gradient) > 1e-3
    assert relative_error(gradient, gradient * (1 + 1e-12)) < 1e-10


def test_floor_only_matters_for_tiny_gradients():
    # Opposite directions would give 1, but the denominator 2e-14 is below the
    # floor 1e-12, so the result is 2e-14 / 1e-12 = 0.02.
    assert relative_error([1e-14], [-1e-14]) == pytest.approx(0.02, rel=1e-12, abs=0.0)
    # A larger floor changes nothing once the norms exceed it.
    assert relative_error([1.0], [2.0], floor=1e-3) == pytest.approx(1.0 / 3.0, rel=1e-15, abs=0.0)


@pytest.mark.parametrize("bad_floor", [0.0, -1e-12, float("nan"), float("inf")])
def test_rejects_non_positive_or_non_finite_floor(bad_floor):
    with pytest.raises(ValueError, match="floor"):
        relative_error([1.0], [1.0], floor=bad_floor)


@pytest.mark.parametrize("first_shape, second_shape", [
    ((3,), (3, 1)), ((3, 1), (3,)), ((2, 3), (3, 2)), ((3,), ()), ((1,), (3,)),
])
def test_rejects_shape_mismatch_instead_of_broadcasting(first_shape, second_shape):
    with pytest.raises(ValueError, match="shapes differ"):
        relative_error(np.ones(first_shape), np.ones(second_shape))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nan_or_infinity_in_either_gradient_gives_nan_without_warning(bad_value):
    good, bad = np.array([1.0, 2.0]), np.array([1.0, bad_value])
    assert np.isnan(relative_error(good, bad))
    assert np.isnan(relative_error(bad, good))
    assert np.isnan(relative_error(bad, bad))


def test_accepts_lists_and_integers():
    assert relative_error([1, 2], [1, 2]) == 0.0
    assert relative_error([3, 4], [0, 0]) == pytest.approx(1.0)


def test_does_not_modify_its_inputs():
    first, second = np.array([1.0, 2.0]), np.array([1.5, 2.5])
    relative_error(first, second)
    np.testing.assert_array_equal(first, [1.0, 2.0])
    np.testing.assert_array_equal(second, [1.5, 2.5])


# ============================ both together ============================
def test_correct_analytic_gradient_passes_and_wrong_one_is_caught():
    """The way every later test uses the two helpers."""
    point = np.random.default_rng(5).normal(size=(4, 3))
    function = lambda x: np.sum(np.tanh(x) ** 2)
    correct = 2 * np.tanh(point) * (1 - np.tanh(point) ** 2)
    numerical = numerical_gradient(function, point)

    assert relative_error(correct, numerical) < 1e-8
    assert relative_error(correct / 2, numerical) > 0.1        # forgotten factor 2
    assert relative_error(-correct, numerical) == pytest.approx(1.0)  # wrong sign


# ========================= check_activation_gradient =========================
class _BrokenTanh(Tanh):
    """Forgets the square: 1 - tanh(x) instead of 1 - tanh(x)^2."""

    def _backward(self, upstream_grad):
        return upstream_grad * (1.0 - self._cached_output)


class _IgnoresUpstreamGradient(Tanh):
    """Returns f'(x) instead of g * f'(x): only a random g exposes it."""

    def _backward(self, upstream_grad):
        return 1.0 - self._cached_output ** 2


class _ScaledIdentity(Activation):
    """f(x) = 3x, written from scratch to test the helper on a new activation."""

    def _forward(self, input_array, training):
        return 3.0 * input_array

    def _backward(self, upstream_grad):
        return 3.0 * upstream_grad


def test_check_activation_gradient_passes_for_correct_activations():
    point = np.random.default_rng(0).normal(size=(4, 3))
    assert check_activation_gradient(Tanh(), point, np.random.default_rng(1)) < 1e-8
    assert check_activation_gradient(_ScaledIdentity(), point, np.random.default_rng(1)) < 1e-8


@pytest.mark.parametrize("broken", [_BrokenTanh, _IgnoresUpstreamGradient])
def test_check_activation_gradient_detects_broken_backward(broken):
    point = np.random.default_rng(2).normal(size=(4, 3))
    assert check_activation_gradient(broken(), point, np.random.default_rng(3)) > 1e-2


def test_check_activation_gradient_returns_float_and_is_reproducible():
    point = np.random.default_rng(4).normal(size=(3, 2))
    first = check_activation_gradient(Tanh(), point, np.random.default_rng(7))
    second = check_activation_gradient(Tanh(), point, np.random.default_rng(7))
    assert type(first) is float and first == second


def test_check_activation_gradient_does_not_modify_the_input():
    point = np.random.default_rng(5).normal(size=(3, 2))
    original = point.copy()
    check_activation_gradient(Tanh(), point, np.random.default_rng(0))
    np.testing.assert_array_equal(point, original)


class _MSEWithoutAveraging(Loss):
    """Value is the mean, but the gradient forgets the factor 1/M."""

    def _value(self, y_true, y_pred):
        return np.mean((y_pred - y_true) ** 2)

    def _gradient(self, y_true, y_pred):
        return 2.0 * (y_pred - y_true)


class _MSEWithWrongSign(Loss):
    def _value(self, y_true, y_pred):
        return np.mean((y_pred - y_true) ** 2)

    def _gradient(self, y_true, y_pred):
        return 2.0 * (y_true - y_pred) / y_pred.size


def test_check_loss_gradient_passes_for_a_correct_loss():
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    assert check_loss_gradient(MSE(), y_true, y_pred) < 1e-8


@pytest.mark.parametrize("broken, minimum_error", [
    (_MSEWithoutAveraging, 0.8),   # gradient 15 times too large: rel = 14/16
    (_MSEWithWrongSign, 0.99),     # opposite direction: rel = 1
])
def test_check_loss_gradient_detects_broken_gradients(broken, minimum_error):
    rng = np.random.default_rng(1)
    y_true, y_pred = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    assert check_loss_gradient(broken(), y_true, y_pred) > minimum_error


def test_check_loss_gradient_does_not_modify_its_arguments():
    rng = np.random.default_rng(2)
    y_true, y_pred = rng.normal(size=(4, 2)), rng.normal(size=(4, 2))
    originals = y_true.copy(), y_pred.copy()
    check_loss_gradient(MSE(), y_true, y_pred)
    np.testing.assert_array_equal(y_true, originals[0])
    np.testing.assert_array_equal(y_pred, originals[1])


def _quadratic_setup():
    """L(w) = sum((A w - y)^2) with gradient 2 A^T (A w - y)."""
    rng = np.random.default_rng(0)
    A, y = rng.normal(size=(5, 3)), rng.normal(size=5)
    parameter = Parameter(rng.normal(size=3), "w")
    loss = lambda: np.sum((A @ parameter.value - y) ** 2)
    parameter.grad = 2 * A.T @ (A @ parameter.value - y)
    return parameter, loss


def test_check_parameter_gradient_passes_for_a_correct_gradient_and_restores_the_value():
    parameter, loss = _quadratic_setup()
    original = parameter.value
    assert check_parameter_gradient(loss, parameter) < 1e-8
    np.testing.assert_array_equal(parameter.value, original)


def test_check_parameter_gradient_detects_a_wrong_gradient():
    parameter, loss = _quadratic_setup()
    parameter.grad = parameter.grad / 2
    assert check_parameter_gradient(loss, parameter) > 0.3


def test_check_parameter_gradient_requires_a_gradient():
    parameter = Parameter([1.0, 2.0], "w")
    with pytest.raises(ValueError, match="w.grad is None"):
        check_parameter_gradient(lambda: 0.0, parameter)


def test_check_parameter_gradient_restores_the_value_when_the_function_raises():
    parameter, _ = _quadratic_setup()
    original = parameter.value

    def failing():
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        check_parameter_gradient(failing, parameter)
    np.testing.assert_array_equal(parameter.value, original)


def test_check_parameter_gradient_perturbs_each_element_by_epsilon():
    parameter = Parameter(np.zeros((2, 2)), "w")
    parameter.grad = np.zeros((2, 2))
    seen = []
    check_parameter_gradient(lambda: seen.append(parameter.value.copy()) or 0.0, parameter, epsilon=0.25)
    assert len(seen) == 8
    for value in seen:
        assert np.count_nonzero(value) == 1 and np.abs(value).sum() == 0.25
