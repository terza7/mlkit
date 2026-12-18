"""Tests of src/mlkit/neural_network/activations.py.

Sections:
    1. Gradients against finite differences (the most important check).
    2. Values and derivatives against independent naive formulas and hand-computed numbers.
    3. Mathematical identities and properties.
    4. Numerical stability: extreme inputs, saturation, precision, NaN and infinity.
    5. Softmax-specific behaviour.
    6. The layer contract: dtypes, shapes, call order, caching, no in-place changes.
    7. Hyperparameters and class structure.

Every activation is created by a *factory* (a class or a lambda), never shared
between tests, because activations keep a cache from their last forward call.
The pytest configuration turns every warning into an error, so any test that
triggers a RuntimeWarning (overflow, invalid value) fails automatically.
"""

import math

import numpy as np
import pytest

from gradcheck import check_activation_gradient, numerical_gradient, relative_error
from mlkit.neural_network.activations import (
    ELU, GELU, SELU, Activation, LeakyReLU, Linear, ReLU, Sigmoid, SiLU, Softmax,
    Softplus, Swish, Tanh, stable_sigmoid,
)

GRADIENT_TOLERANCE = 1e-7
SELU_ALPHA = 1.6732632423543772   # published constants (Klambauer et al., 2017)
SELU_SCALE = 1.0507009873554805
LN2, LN3 = math.log(2.0), math.log(3.0)

ELEMENTWISE_FACTORIES = {
    "linear": Linear,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "leaky_relu_0.2": lambda: LeakyReLU(0.2),
    "leaky_relu_0": lambda: LeakyReLU(0.0),
    "leaky_relu_1": lambda: LeakyReLU(1.0),
    "elu": ELU,
    "elu_0.7": lambda: ELU(0.7),
    "elu_2.5": lambda: ELU(2.5),
    "selu": SELU,
    "softplus": Softplus,
    "swish": Swish,
    "gelu": GELU,
}
NON_MONOTONIC = {"swish", "gelu"}

ELEMENTWISE = [pytest.param(factory, id=name) for name, factory in ELEMENTWISE_FACTORIES.items()]
ALL = ELEMENTWISE + [pytest.param(Softmax, id="softmax")]
MONOTONIC = [param for param in ELEMENTWISE if param.id not in NON_MONOTONIC]


def away_from_kinks(rng, shape, scale=2.0):
    """Normal samples with |x| >= 0.1, so ReLU-like kinks at 0 are never straddled."""
    x = rng.normal(scale=scale, size=shape)
    return np.where(np.abs(x) < 0.1, 0.5, x)


def forward_backward(factory, x, upstream=None):
    """Fresh activation: forward(x), then backward(upstream or ones)."""
    activation = factory()
    output = activation.forward(x)
    upstream = np.ones_like(output) if upstream is None else upstream
    return output, activation.backward(upstream)


# =============================================================================
# 1. Gradients against finite differences
# =============================================================================
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (7, 1), (3, 5), (10, 3)])
@pytest.mark.parametrize("factory", ALL)
def test_backward_matches_finite_differences(factory, shape, seed):
    rng = np.random.default_rng(seed)
    error = check_activation_gradient(factory(), away_from_kinks(rng, shape), rng)
    assert error < GRADIENT_TOLERANCE


@pytest.mark.parametrize("shape", [(), (5,), (2, 3, 4), (1, 1, 1, 2)])
@pytest.mark.parametrize("factory", ELEMENTWISE)
def test_element_wise_backward_matches_finite_differences_for_any_shape(factory, shape):
    rng = np.random.default_rng(10)
    error = check_activation_gradient(factory(), away_from_kinks(rng, shape), rng)
    assert error < GRADIENT_TOLERANCE


@pytest.mark.parametrize("factory", ALL)
def test_backward_matches_finite_differences_for_large_inputs(factory):
    """|x| up to ~15, where sigmoid-like functions start to saturate."""
    rng = np.random.default_rng(11)
    error = check_activation_gradient(factory(), away_from_kinks(rng, (6, 5), scale=5.0), rng)
    assert error < 1e-6


@pytest.mark.parametrize("factory", ALL)
def test_backward_scales_the_upstream_gradient_linearly(factory):
    """backward(a*g1 + b*g2) = a*backward(g1) + b*backward(g2): dL/dx is linear in g."""
    rng = np.random.default_rng(12)
    x = away_from_kinks(rng, (4, 3))
    first, second = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    activation = factory()
    activation.forward(x)
    combined = activation.backward(2.0 * first - 3.0 * second)
    separate = 2.0 * activation.backward(first) - 3.0 * activation.backward(second)
    np.testing.assert_allclose(combined, separate, rtol=1e-12, atol=1e-14)


def test_backward_composes_through_a_chain_of_activations():
    """Backpropagation through several activations equals the numerical gradient of the chain."""
    rng = np.random.default_rng(13)
    chain = [GELU(), ELU(0.5), Swish(), Tanh(), Softplus(), LeakyReLU(0.3), SELU(), Softmax()]
    x = away_from_kinks(rng, (5, 4))
    upstream = rng.normal(size=(5, 4))

    def run(z):
        for activation in chain:
            z = activation.forward(z)
        return z

    run(x)
    gradient = upstream
    for activation in reversed(chain):
        gradient = activation.backward(gradient)
    numerical = numerical_gradient(lambda z: np.sum(run(z) * upstream), x)
    assert relative_error(gradient, numerical) < GRADIENT_TOLERANCE


@pytest.mark.parametrize("x", [-55.0, -51.0, -50.0, -49.0, -10.0, 10.0, 49.0, 50.0, 51.0, 55.0])
def test_gelu_gradient_is_correct_around_the_clipping_bound(x):
    point = np.array([[x - 0.3, x, x + 0.3]])
    assert check_activation_gradient(GELU(), point, np.random.default_rng(0)) < GRADIENT_TOLERANCE


# =============================================================================
# 2. Values and derivatives against references
# =============================================================================
def _naive_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _naive_elu(alpha):
    value = lambda x: np.where(x > 0, x, alpha * (np.exp(x) - 1.0))
    derivative = lambda x: np.where(x > 0, 1.0, alpha * np.exp(x))
    return value, derivative


def _naive_leaky(alpha):
    return (lambda x: np.where(x > 0, x, alpha * x),
            lambda x: np.where(x > 0, 1.0, alpha))


def _naive_gelu():
    c = math.sqrt(2.0 / math.pi)
    u = lambda x: c * (x + 0.044715 * x ** 3)
    du = lambda x: c * (1.0 + 3 * 0.044715 * x ** 2)
    value = lambda x: 0.5 * x * (1.0 + np.tanh(u(x)))
    derivative = lambda x: 0.5 * (1 + np.tanh(u(x))) + 0.5 * x * (1 - np.tanh(u(x)) ** 2) * du(x)
    return value, derivative


_ELU_1, _ELU_07, _ELU_25 = _naive_elu(1.0), _naive_elu(0.7), _naive_elu(2.5)

# Independent textbook formulas (value, derivative), valid without overflow for |x| <= 20.
NAIVE_REFERENCES = {
    "linear": (lambda x: x, lambda x: np.ones_like(x)),
    "sigmoid": (_naive_sigmoid, lambda x: _naive_sigmoid(x) * (1 - _naive_sigmoid(x))),
    "tanh": (lambda x: (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x)),
             lambda x: 4.0 / (np.exp(x) + np.exp(-x)) ** 2),          # sech^2
    "relu": (lambda x: np.where(x > 0, x, 0.0), lambda x: np.where(x > 0, 1.0, 0.0)),
    "leaky_relu": _naive_leaky(0.01),
    "leaky_relu_0.2": _naive_leaky(0.2),
    "leaky_relu_0": _naive_leaky(0.0),
    "leaky_relu_1": _naive_leaky(1.0),
    "elu": _ELU_1,
    "elu_0.7": _ELU_07,
    "elu_2.5": _ELU_25,
    "selu": (lambda x: SELU_SCALE * np.where(x > 0, x, SELU_ALPHA * (np.exp(x) - 1)),
             lambda x: SELU_SCALE * np.where(x > 0, 1.0, SELU_ALPHA * np.exp(x))),
    "softplus": (lambda x: np.log(1.0 + np.exp(x)), _naive_sigmoid),
    "swish": (lambda x: x * _naive_sigmoid(x),
              lambda x: _naive_sigmoid(x) + x * _naive_sigmoid(x) * (1 - _naive_sigmoid(x))),
    "gelu": _naive_gelu(),
}
REFERENCE_CASES = [pytest.param(ELEMENTWISE_FACTORIES[name], *NAIVE_REFERENCES[name], id=name)
                   for name in ELEMENTWISE_FACTORIES]
GRID = np.linspace(-20.0, 20.0, 401).reshape(1, -1)   # contains 0 exactly (step 0.1)


@pytest.mark.parametrize("factory, value, derivative", REFERENCE_CASES)
def test_forward_matches_naive_formula(factory, value, derivative):
    np.testing.assert_allclose(factory().forward(GRID), value(GRID), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("factory, value, derivative", REFERENCE_CASES)
def test_backward_equals_upstream_times_naive_derivative(factory, value, derivative):
    """Includes x = 0, so the kink conventions (ReLU 0, LeakyReLU alpha, ELU alpha) are checked too."""
    upstream = np.random.default_rng(0).normal(size=GRID.shape)
    _, gradient = forward_backward(factory, GRID, upstream)
    np.testing.assert_allclose(gradient, upstream * derivative(GRID), rtol=1e-10, atol=1e-14)


def test_every_element_wise_activation_has_a_reference():
    assert set(NAIVE_REFERENCES) == set(ELEMENTWISE_FACTORIES)


KNOWN_VALUES = [
    pytest.param(Linear, [-3.5, 0.0, 2.0], [-3.5, 0.0, 2.0], id="linear"),
    pytest.param(Sigmoid, [0.0, LN3, -LN3], [0.5, 0.75, 0.25], id="sigmoid"),
    pytest.param(Tanh, [0.0, LN2, -LN2], [0.0, 0.6, -0.6], id="tanh"),
    pytest.param(ReLU, [-2.0, -0.5, 0.0, 0.5, 3.0], [0.0, 0.0, 0.0, 0.5, 3.0], id="relu"),
    pytest.param(lambda: LeakyReLU(0.1), [-2.0, 0.0, 3.0], [-0.2, 0.0, 3.0], id="leaky_relu_0.1"),
    pytest.param(LeakyReLU, [-100.0], [-1.0], id="leaky_relu_default_0.01"),
    pytest.param(ELU, [-LN2, 0.0, 2.0], [-0.5, 0.0, 2.0], id="elu"),
    pytest.param(lambda: ELU(2.0), [-LN2], [-1.0], id="elu_2"),
    pytest.param(SELU, [1.0, 0.0, -LN2], [SELU_SCALE, 0.0, -0.5 * SELU_SCALE * SELU_ALPHA], id="selu"),
    pytest.param(Softplus, [0.0, LN3, -LN3], [LN2, math.log(4.0), math.log(4.0 / 3.0)], id="softplus"),
    pytest.param(Swish, [0.0, LN3, -LN3], [0.0, 0.75 * LN3, -0.25 * LN3], id="swish"),
    pytest.param(GELU, [0.0], [0.0], id="gelu"),
    pytest.param(Softmax, [0.0, LN2, math.log(5.0)], [0.125, 0.25, 0.625], id="softmax"),
]


@pytest.mark.parametrize("factory, inputs, expected", KNOWN_VALUES)
def test_forward_known_values(factory, inputs, expected):
    np.testing.assert_allclose(factory().forward([inputs]), [expected], rtol=1e-14, atol=1e-15)


DERIVATIVE_AT_ZERO = {
    "linear": 1.0, "sigmoid": 0.25, "tanh": 1.0, "relu": 0.0,
    "leaky_relu": 0.01, "leaky_relu_0.2": 0.2, "leaky_relu_0": 0.0, "leaky_relu_1": 1.0,
    "elu": 1.0, "elu_0.7": 0.7, "elu_2.5": 2.5, "selu": SELU_SCALE * SELU_ALPHA,
    "softplus": 0.5, "swish": 0.5, "gelu": 0.5,
}


@pytest.mark.parametrize("name", list(ELEMENTWISE_FACTORIES))
def test_derivative_at_zero_follows_the_documented_convention(name):
    _, gradient = forward_backward(ELEMENTWISE_FACTORIES[name], np.zeros((1, 1)))
    assert gradient[0, 0] == pytest.approx(DERIVATIVE_AT_ZERO[name], rel=1e-15, abs=0.0)


@pytest.mark.parametrize("factory, x, expected", [
    pytest.param(Sigmoid, LN3, 0.75 * 0.25, id="sigmoid"),
    pytest.param(Tanh, LN2, 1 - 0.36, id="tanh"),
    pytest.param(ELU, -LN2, 0.5, id="elu"),
    pytest.param(Softplus, LN3, 0.75, id="softplus"),
    pytest.param(Swish, LN3, 0.75 + LN3 * 0.75 * 0.25, id="swish"),
    pytest.param(lambda: LeakyReLU(0.3), -4.0, 0.3, id="leaky_relu"),
    pytest.param(ReLU, 2.0, 1.0, id="relu"),
])
def test_derivative_known_values(factory, x, expected):
    _, gradient = forward_backward(factory, np.array([[x]]))
    assert gradient[0, 0] == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_gelu_is_close_to_but_not_equal_to_the_exact_erf_gelu():
    grid = np.linspace(-6.0, 6.0, 1201)
    exact = np.array([x * 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) for x in grid])
    deviation = np.max(np.abs(GELU().forward(grid) - exact))
    assert 4e-4 < deviation < 5e-4     # the tanh approximation, documented as ~4.7e-4


@pytest.mark.parametrize("x", [-1000.0, -50.0, -1.0, -1e-8, 0.0, 1e-8, 1.0, 50.0, 1000.0])
def test_stable_sigmoid_matches_math_reference(x):
    expected = 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))
    assert float(stable_sigmoid(x)) == pytest.approx(expected, rel=1e-15, abs=0.0)


# =============================================================================
# 3. Identities and properties
# =============================================================================
WIDE_GRID = np.linspace(-50.0, 50.0, 2001).reshape(1, -1)


def test_sigmoid_is_symmetric_and_relates_to_tanh():
    s = Sigmoid().forward(GRID)
    np.testing.assert_allclose(Sigmoid().forward(-GRID), 1.0 - s, atol=1e-15)
    np.testing.assert_allclose(Tanh().forward(GRID), 2.0 * Sigmoid().forward(2 * GRID) - 1.0, atol=1e-15)


@pytest.mark.parametrize("factory", [Tanh, Linear])
def test_odd_functions(factory):
    np.testing.assert_allclose(factory().forward(-GRID), -factory().forward(GRID), rtol=1e-15, atol=0)


def test_relu_equals_half_of_x_plus_abs_x():
    np.testing.assert_array_equal(ReLU().forward(GRID), (GRID + np.abs(GRID)) / 2)


def test_leaky_relu_with_slope_zero_is_relu_and_with_slope_one_is_linear():
    for other, alpha in [(ReLU, 0.0), (Linear, 1.0)]:
        upstream = np.random.default_rng(1).normal(size=GRID.shape)
        expected_value, expected_gradient = forward_backward(other, GRID, upstream)
        value, gradient = forward_backward(lambda: LeakyReLU(alpha), GRID, upstream)
        np.testing.assert_array_equal(value, expected_value)
        np.testing.assert_array_equal(gradient, expected_gradient)


def test_selu_is_scale_times_elu_with_alpha():
    upstream = np.random.default_rng(2).normal(size=GRID.shape)
    selu_value, selu_gradient = forward_backward(SELU, GRID, upstream)
    elu_value, elu_gradient = forward_backward(lambda: ELU(SELU_ALPHA), GRID, upstream)
    np.testing.assert_allclose(selu_value, SELU_SCALE * elu_value, rtol=1e-15)
    np.testing.assert_allclose(selu_gradient, SELU_SCALE * elu_gradient, rtol=1e-15)


def test_elu_with_alpha_one_has_a_continuous_derivative_at_zero():
    _, gradient = forward_backward(ELU, np.array([[-1e-9, 1e-9]]))
    np.testing.assert_allclose(gradient, [[1.0, 1.0]], rtol=1e-8)


def test_elu_with_other_alpha_has_a_jump_in_the_derivative_at_zero():
    _, gradient = forward_backward(lambda: ELU(0.5), np.array([[-1e-9, 1e-9]]))
    np.testing.assert_allclose(gradient, [[0.5, 1.0]], rtol=1e-8)


def test_softplus_identities():
    value = Softplus().forward(WIDE_GRID)
    np.testing.assert_allclose(value - Softplus().forward(-WIDE_GRID), WIDE_GRID, atol=1e-13)
    assert np.all(value >= np.maximum(WIDE_GRID, 0.0))            # smooth upper bound of ReLU
    assert np.all(value - np.maximum(WIDE_GRID, 0.0) <= LN2 + 1e-15)  # gap is largest at 0
    _, gradient = forward_backward(Softplus, WIDE_GRID)
    np.testing.assert_array_equal(gradient, Sigmoid().forward(WIDE_GRID))  # f' = sigmoid


def test_swish_is_x_times_sigmoid_and_silu_is_the_same_class():
    np.testing.assert_allclose(Swish().forward(GRID), GRID * Sigmoid().forward(GRID), rtol=1e-15)
    assert SiLU is Swish


@pytest.mark.parametrize("factory", [Swish, GELU])
def test_difference_of_mirrored_values_is_the_input(factory):
    np.testing.assert_allclose(factory().forward(GRID) - factory().forward(-GRID), GRID, atol=1e-13)


def _argmin_by_bisection(factory, low, high):
    """Zero of the derivative (from backward) on [low, high], where it changes sign - to +."""
    activation = factory()
    for _ in range(200):
        middle = (low + high) / 2
        activation.forward(np.array([[middle]]))
        if activation.backward(np.ones((1, 1)))[0, 0] < 0:
            low = middle
        else:
            high = middle
    x = (low + high) / 2
    return x, factory().forward(np.array([[x]]))[0, 0]


def test_swish_minimum_satisfies_f_equals_x_plus_one():
    """f'(x*) = 0 gives 1 + x*(1 - s) = 0, i.e. s = 1 + 1/x*, so f(x*) = x* s = x* + 1."""
    x, value = _argmin_by_bisection(Swish, -3.0, 0.0)
    assert x == pytest.approx(-1.2784645427610738, abs=1e-12)
    assert value == pytest.approx(x + 1.0, abs=1e-14)
    assert np.min(Swish().forward(WIDE_GRID)) >= value


def test_gelu_minimum_location_and_value():
    x, value = _argmin_by_bisection(GELU, -3.0, 0.0)
    assert x == pytest.approx(-0.75246, abs=1e-4)
    assert value == pytest.approx(-0.17004, abs=1e-4)
    assert np.min(GELU().forward(WIDE_GRID)) >= value


RANGES = {   # (lower bound, upper bound) of the values on WIDE_GRID
    "sigmoid": (0.0, 1.0), "tanh": (-1.0, 1.0), "relu": (0.0, np.inf), "softplus": (0.0, np.inf),
    "elu": (-1.0, np.inf), "elu_0.7": (-0.7, np.inf), "elu_2.5": (-2.5, np.inf),
    "selu": (-SELU_SCALE * SELU_ALPHA, np.inf),
    "swish": (-0.27846454276107381, np.inf), "gelu": (-0.17005, np.inf),
}


@pytest.mark.parametrize("name", list(RANGES))
def test_output_ranges(name):
    lower, upper = RANGES[name]
    values = ELEMENTWISE_FACTORIES[name]().forward(WIDE_GRID)
    assert np.all(values >= lower - 1e-15) and np.all(values <= upper)


def test_sigmoid_and_tanh_are_strictly_inside_their_range_for_moderate_inputs():
    moderate = np.linspace(-15.0, 15.0, 301)
    assert np.all((Sigmoid().forward(moderate) > 0) & (Sigmoid().forward(moderate) < 1))
    assert np.all(np.abs(Tanh().forward(np.linspace(-9.0, 9.0, 181))) < 1)


@pytest.mark.parametrize("factory", MONOTONIC)
def test_monotonic_activations_never_decrease(factory):
    values = factory().forward(np.linspace(-50.0, 50.0, 10001))
    assert np.all(np.diff(values) >= 0)


@pytest.mark.parametrize("factory", MONOTONIC)
def test_monotonic_activations_have_non_negative_derivatives(factory):
    _, gradient = forward_backward(factory, WIDE_GRID)
    assert np.all(gradient >= 0)


@pytest.mark.parametrize("factory", [pytest.param(Swish, id="swish"), pytest.param(GELU, id="gelu")])
def test_non_monotonic_activations_really_decrease_somewhere(factory):
    values = factory().forward(np.linspace(-5.0, 0.0, 501))
    assert np.any(np.diff(values) < 0)


def test_maximum_derivatives_of_sigmoid_and_tanh_are_at_zero():
    _, sigmoid_gradient = forward_backward(Sigmoid, GRID)
    _, tanh_gradient = forward_backward(Tanh, GRID)
    assert sigmoid_gradient.max() == 0.25 and tanh_gradient.max() == 1.0
    assert np.argmax(sigmoid_gradient) == np.argmax(tanh_gradient) == 200   # GRID[0, 200] == 0


def test_selu_self_normalizes_a_standard_normal_input():
    """For z ~ N(0, 1): E[SELU(z)] = 0 and Var[SELU(z)] = 1 (the fixed point of SELU)."""
    z = np.random.default_rng(0).standard_normal(2_000_000)
    output = SELU().forward(z)
    assert abs(output.mean()) < 3e-3 and abs(output.var() - 1.0) < 3e-3


def test_selu_keeps_mean_and_variance_through_a_deep_lecun_normal_network():
    rng = np.random.default_rng(1)
    signal = rng.standard_normal((2000, 100))
    for _ in range(30):
        weights = rng.normal(0.0, np.sqrt(1.0 / 100), size=(100, 100))   # LeCun normal
        signal = SELU().forward(signal @ weights)
    assert abs(signal.mean()) < 0.1 and abs(signal.var() - 1.0) < 0.2


# =============================================================================
# 4. Numerical stability
# =============================================================================
FLOAT_MAX = np.finfo(np.float64).max
TINY = np.finfo(np.float64).smallest_subnormal
EXTREME = np.array([[-FLOAT_MAX, -1e300, -1e10, -1000.0, -746.0, -710.0, -50.0, -1e-300, -TINY,
                     -0.0, 0.0, TINY, 1e-300, 50.0, 710.0, 746.0, 1000.0, 1e10, 1e300, FLOAT_MAX]])


@pytest.mark.parametrize("factory", ELEMENTWISE)
def test_extreme_finite_inputs_give_finite_values_and_gradients(factory):
    # Underflow (exp(-1000) = 0) is harmless and therefore ignored; overflow,
    # division by zero and invalid operations must never happen.
    # SELU's true value SCALE * x exceeds float64 for x > ~1.71e308 (tested below).
    inputs = np.clip(EXTREME, -1e300, 1e300) if factory is SELU else EXTREME
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        upstream = np.random.default_rng(0).normal(size=inputs.shape)
        value, gradient = forward_backward(factory, inputs, upstream)
    assert np.all(np.isfinite(value)) and np.all(np.isfinite(gradient))


def test_selu_overflows_only_where_the_true_value_exceeds_float64():
    limit = FLOAT_MAX / SELU_SCALE
    assert np.isfinite(SELU().forward([[np.nextafter(limit, 0)]]))[0, 0]
    with pytest.warns(RuntimeWarning, match="overflow"):
        value = SELU().forward([[FLOAT_MAX]])
    assert value[0, 0] == np.inf


def test_softmax_with_extreme_finite_logits_gives_finite_probabilities():
    logits = np.array([[FLOAT_MAX, -FLOAT_MAX, 0.0], [-FLOAT_MAX, -FLOAT_MAX, -FLOAT_MAX],
                       [1e300, 1e300, -1e300]])
    value, gradient = forward_backward(Softmax, logits, np.ones((3, 3)))
    np.testing.assert_array_equal(value, [[1, 0, 0], [1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0]])
    assert np.all(np.isfinite(gradient))


@pytest.mark.parametrize("factory, x, expected", [
    pytest.param(Sigmoid, [-1000.0, 1000.0], [0.0, 1.0], id="sigmoid"),
    pytest.param(Tanh, [-1000.0, 1000.0], [-1.0, 1.0], id="tanh"),
    pytest.param(Softplus, [-1000.0, 1000.0, 40.0], [0.0, 1000.0, 40.0], id="softplus"),
    pytest.param(ELU, [-1000.0], [-1.0], id="elu"),
    pytest.param(lambda: ELU(0.7), [-1000.0], [-0.7], id="elu_0.7"),
    pytest.param(SELU, [-1000.0], [-SELU_SCALE * SELU_ALPHA], id="selu"),
    pytest.param(Swish, [-1000.0, 1000.0], [0.0, 1000.0], id="swish"),
    pytest.param(GELU, [-1000.0, 1000.0], [0.0, 1000.0], id="gelu"),
])
def test_saturation_gives_exact_limits(factory, x, expected):
    np.testing.assert_array_equal(factory().forward([x]), [expected])


@pytest.mark.parametrize("factory, x", [
    pytest.param(Sigmoid, [-1000.0, 1000.0], id="sigmoid"),
    pytest.param(Tanh, [-1000.0, 1000.0], id="tanh"),
    pytest.param(ELU, [-1000.0], id="elu"),
    pytest.param(Swish, [-1000.0], id="swish"),
    pytest.param(GELU, [-1000.0], id="gelu"),
    pytest.param(Softplus, [-1000.0], id="softplus"),
])
def test_saturated_regions_have_zero_gradient(factory, x):
    _, gradient = forward_backward(factory, np.array([x]))
    np.testing.assert_array_equal(gradient, np.zeros((1, len(x))))


@pytest.mark.parametrize("x", [-1e-10, -1e-5, -1e-15])
def test_elu_keeps_relative_precision_for_tiny_negative_inputs(x):
    """expm1 is needed: exp(x) - 1 loses about |log10(|x|)| digits here."""
    assert ELU().forward([[x]])[0, 0] == pytest.approx(math.expm1(x), rel=1e-15, abs=0.0)
    assert SELU().forward([[x]])[0, 0] == pytest.approx(SELU_SCALE * SELU_ALPHA * math.expm1(x), rel=1e-15, abs=0.0)


@pytest.mark.parametrize("x", [-700.0, -50.0, -20.0, 20.0, 35.0])
def test_softplus_keeps_relative_precision(x):
    expected = math.log1p(math.exp(x)) if x < 0 else x + math.log1p(math.exp(-x))
    assert Softplus().forward([[x]])[0, 0] == pytest.approx(expected, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("x", [-700.0, -100.0, -30.0])
def test_sigmoid_and_swish_keep_relative_precision_for_negative_inputs(x):
    expected_sigmoid = math.exp(x) / (1.0 + math.exp(x))
    assert Sigmoid().forward([[x]])[0, 0] == pytest.approx(expected_sigmoid, rel=1e-14, abs=0.0)
    assert Swish().forward([[x]])[0, 0] == pytest.approx(x * expected_sigmoid, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("x", [-5.0, -8.0, -10.0, -15.0, -20.0])
def test_gelu_keeps_relative_precision_in_the_negative_tail(x):
    """0.5 x (1 + tanh(u)) cancels to 0 for x < ~-8; x * sigmoid(2u) does not."""
    u = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)
    expected = x / (1.0 + math.exp(-2.0 * u))
    value = GELU().forward([[x]])[0, 0]
    assert value != 0.0 and value == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("x", [49.0, 49.9, 50.0, 50.1, 51.0, 1e5, -49.0, -49.9, -50.0, -50.1, -51.0, -1e5])
def test_gelu_clipping_changes_neither_value_nor_derivative(x):
    """Reference computed without clipping (x^3 does not overflow for these x)."""
    c = math.sqrt(2.0 / math.pi)
    s = float(stable_sigmoid(2.0 * c * (x + 0.044715 * x ** 3)))
    du = c * (1.0 + 3 * 0.044715 * x ** 2)
    value, gradient = forward_backward(GELU, np.array([[x]]))
    assert value[0, 0] == x * s
    assert gradient[0, 0] == pytest.approx(s + x * s * (1.0 - s) * 2.0 * du, rel=1e-14, abs=1e-300)


@pytest.mark.parametrize("factory", ELEMENTWISE)
def test_nan_input_propagates_silently_and_only_to_its_own_element(factory):
    x = np.array([[1.5, np.nan, -2.0], [np.nan, 0.3, 4.0]])
    value, gradient = forward_backward(factory, x)
    expected_nan = np.isnan(x)
    np.testing.assert_array_equal(np.isnan(value), expected_nan)
    clean_value, clean_gradient = forward_backward(factory, np.nan_to_num(x, nan=7.0))
    np.testing.assert_array_equal(value[~expected_nan], clean_value[~expected_nan])
    np.testing.assert_array_equal(gradient[~expected_nan], clean_gradient[~expected_nan])


@pytest.mark.parametrize("factory", ALL)
def test_nan_in_the_upstream_gradient_propagates_only_where_it_enters(factory):
    x = away_from_kinks(np.random.default_rng(3), (3, 4))
    upstream = np.ones((3, 4))
    upstream[1, 2] = np.nan
    _, gradient = forward_backward(factory, x, upstream)
    if factory is Softmax:   # backward mixes a row: NaN spreads over row 1 only
        assert np.all(np.isnan(gradient[1])) and not np.any(np.isnan(gradient[[0, 2]]))
    else:
        np.testing.assert_array_equal(np.isnan(gradient), np.isnan(upstream))


@pytest.mark.parametrize("factory, x, expected", [
    pytest.param(Sigmoid, [-np.inf, np.inf], [0.0, 1.0], id="sigmoid"),
    pytest.param(Tanh, [-np.inf, np.inf], [-1.0, 1.0], id="tanh"),
    pytest.param(ReLU, [-np.inf, np.inf], [0.0, np.inf], id="relu"),
    pytest.param(Linear, [-np.inf, np.inf], [-np.inf, np.inf], id="linear"),
    pytest.param(ELU, [-np.inf, np.inf], [-1.0, np.inf], id="elu"),
    pytest.param(SELU, [-np.inf], [-SELU_SCALE * SELU_ALPHA], id="selu"),
    pytest.param(Softplus, [-np.inf, np.inf], [0.0, np.inf], id="softplus"),
])
def test_infinite_inputs_give_the_mathematical_limit(factory, x, expected):
    np.testing.assert_array_equal(factory().forward([x]), [expected])


@pytest.mark.parametrize("factory", ELEMENTWISE)
def test_no_overflow_warning_for_the_discarded_branch_of_np_where(factory):
    """np.where evaluates both branches; e.g. ELU must not compute exp(1000) for x = 1000."""
    x = np.array([[-1000.0, 1000.0, 800.0, -800.0]])
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        forward_backward(factory, x)


# =============================================================================
# 5. Softmax
# =============================================================================
def test_softmax_rows_are_probability_distributions():
    logits = np.random.default_rng(0).normal(scale=5.0, size=(20, 7))
    probabilities = Softmax().forward(logits)
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-15)


def test_softmax_is_invariant_to_a_different_shift_in_every_row():
    logits = np.random.default_rng(1).normal(size=(5, 4))
    shifts = np.array([[-100.0], [0.5], [3.0], [700.0], [-1e5]])
    np.testing.assert_allclose(Softmax().forward(logits + shifts), Softmax().forward(logits),
                               rtol=1e-10, atol=1e-15)


def test_softmax_survives_huge_logits():
    probabilities = Softmax().forward([[1000.0, 1000.0, -1000.0], [1e5, 0.0, -1e5]])
    np.testing.assert_array_equal(probabilities, [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])


def test_softmax_of_equal_logits_is_uniform():
    for num_classes in (1, 2, 3, 10):
        np.testing.assert_allclose(Softmax().forward(np.full((2, num_classes), 4.2)), 1.0 / num_classes)


def test_softmax_with_one_class_is_one_and_has_zero_gradient():
    value, gradient = forward_backward(Softmax, np.array([[3.0], [-7.0]]), np.array([[2.0], [5.0]]))
    np.testing.assert_array_equal(value, [[1.0], [1.0]])
    np.testing.assert_array_equal(gradient, [[0.0], [0.0]])


def test_softmax_of_two_classes_is_sigmoid_of_the_difference():
    logits = np.random.default_rng(2).normal(scale=3.0, size=(10, 2))
    probabilities = Softmax().forward(logits)
    np.testing.assert_allclose(probabilities[:, 0], stable_sigmoid(logits[:, 0] - logits[:, 1]), rtol=1e-14)


def test_softmax_rows_are_computed_independently():
    logits = np.random.default_rng(3).normal(size=(6, 4))
    batch = Softmax().forward(logits)
    for row in range(6):
        np.testing.assert_allclose(batch[row], Softmax().forward(logits[row:row + 1])[0], rtol=1e-15)


def test_softmax_is_equivariant_to_permuting_the_classes():
    logits = np.random.default_rng(4).normal(size=(3, 5))
    permutation = np.array([3, 0, 4, 1, 2])
    np.testing.assert_allclose(Softmax().forward(logits[:, permutation]),
                               Softmax().forward(logits)[:, permutation], rtol=1e-15)


def test_softmax_backward_equals_the_explicit_jacobian_product():
    rng = np.random.default_rng(5)
    logits, upstream = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    probabilities, gradient = forward_backward(Softmax, logits, upstream)
    for row in range(4):
        s = probabilities[row]
        jacobian = np.diag(s) - np.outer(s, s)             # J_ij = s_i (delta_ij - s_j)
        np.testing.assert_allclose(gradient[row], upstream[row] @ jacobian, rtol=1e-12, atol=1e-15)


def test_softmax_gradient_rows_sum_to_zero_and_constant_upstream_gives_zero():
    rng = np.random.default_rng(6)
    logits = rng.normal(size=(5, 4))
    _, gradient = forward_backward(Softmax, logits, rng.normal(size=(5, 4)))
    np.testing.assert_allclose(gradient.sum(axis=1), 0.0, atol=1e-15)
    _, constant = forward_backward(Softmax, logits, np.full((5, 4), 3.7))
    np.testing.assert_allclose(constant, 0.0, atol=1e-15)


def test_softmax_minus_infinity_masks_a_class():
    value, gradient = forward_backward(Softmax, np.array([[0.0, -np.inf, LN3]]), np.array([[1.0, 2.0, 3.0]]))
    np.testing.assert_allclose(value, [[0.25, 0.0, 0.75]], rtol=1e-15)
    assert np.all(np.isfinite(gradient)) and gradient[0, 1] == 0.0


@pytest.mark.parametrize("bad_row", [[np.inf, 1.0, 2.0], [-np.inf, -np.inf, -np.inf], [np.nan, 1.0, 2.0]])
def test_softmax_row_without_finite_maximum_gives_nan_silently_and_only_in_that_row(bad_row):
    logits = np.array([[1.0, 2.0, 3.0], bad_row, [0.0, 0.0, 0.0]])
    value, gradient = forward_backward(Softmax, logits)
    assert np.all(np.isnan(value[1]))
    np.testing.assert_allclose(value[[0, 2]], Softmax().forward(logits[[0, 2]]), rtol=1e-15)
    assert not np.any(np.isnan(gradient[[0, 2]]))


@pytest.mark.parametrize("bad_shape", [(), (5,), (2, 3, 4), (3, 0), (1, 1, 1)])
def test_softmax_requires_a_2d_input_with_at_least_one_class(bad_shape):
    with pytest.raises(ValueError, match="Softmax expects a 2-D array"):
        Softmax().forward(np.zeros(bad_shape))


def test_softmax_failed_forward_keeps_the_previous_cache():
    softmax, reference = Softmax(), Softmax()
    logits, upstream = np.random.default_rng(7).normal(size=(2, 3)), np.ones((2, 3))
    upstream[0, 0] = 5.0
    softmax.forward(logits)
    reference.forward(logits)
    with pytest.raises(ValueError):
        softmax.forward(np.zeros(4))
    np.testing.assert_array_equal(softmax.backward(upstream), reference.backward(upstream))


# =============================================================================
# 6. The layer contract
# =============================================================================
@pytest.fixture
def batch():
    rng = np.random.default_rng(42)
    return away_from_kinks(rng, (3, 4)), rng.normal(size=(3, 4))


@pytest.mark.parametrize("factory", ALL)
def test_output_has_input_shape_and_float64_dtype(factory, batch):
    x, upstream = batch
    value, gradient = forward_backward(factory, x, upstream)
    assert value.shape == gradient.shape == (3, 4)
    assert value.dtype == gradient.dtype == np.float64


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int8, np.int32, np.int64, np.uint8, bool])
@pytest.mark.parametrize("factory", ALL)
def test_other_real_dtypes_are_converted_to_float64(factory, dtype):
    x = np.array([[0, 1, 2], [1, 0, 3]]).astype(dtype)
    value, gradient = forward_backward(factory, x, np.ones((2, 3), dtype=dtype))
    reference_value, reference_gradient = forward_backward(factory, x.astype(np.float64))
    assert value.dtype == gradient.dtype == np.float64
    np.testing.assert_array_equal(value, reference_value)
    np.testing.assert_array_equal(gradient, reference_gradient)


@pytest.mark.parametrize("factory", ALL)
def test_python_lists_and_nested_lists_work(factory, batch):
    x, upstream = batch
    value, gradient = forward_backward(factory, x.tolist(), upstream.tolist())
    reference_value, reference_gradient = forward_backward(factory, x, upstream)
    np.testing.assert_array_equal(value, reference_value)
    np.testing.assert_array_equal(gradient, reference_gradient)


@pytest.mark.parametrize("bad_input", [
    [["1.5", "2.0"]], [["a", "b"]], [[None, 1.0]], [[1 + 2j, 1.0]], np.array([[1 + 0j]]),
    np.array([[object(), 1.0]], dtype=object), np.array([["2020-01-01"]], dtype="datetime64[D]"),
])
@pytest.mark.parametrize("factory", ALL)
def test_non_real_input_raises_type_error(factory, bad_input):
    activation = factory()
    with pytest.raises(TypeError, match="expected real numbers"):
        activation.forward(bad_input)
    with pytest.raises(RuntimeError):      # the failed forward left no cache
        activation.backward(np.ones((1, 1)))


@pytest.mark.parametrize("factory", ALL)
def test_non_real_upstream_gradient_raises_type_error(factory, batch):
    activation = factory()
    activation.forward(batch[0])
    with pytest.raises(TypeError, match="expected real numbers"):
        activation.backward(np.full((3, 4), "1"))


@pytest.mark.parametrize("factory", ALL)
def test_ragged_nested_list_raises_value_error(factory):
    with pytest.raises(ValueError):
        factory().forward([[1.0, 2.0], [3.0]])


@pytest.mark.parametrize("factory", ALL)
def test_backward_before_forward_raises(factory):
    with pytest.raises(RuntimeError, match="before forward"):
        factory().backward(np.ones((3, 4)))


@pytest.mark.parametrize("bad_shape", [(4, 3), (3,), (4,), (1, 4), (3, 1), (1, 1), (3, 4, 1), (1, 3, 4), (), (2, 4), (12,)])
@pytest.mark.parametrize("factory", ALL)
def test_backward_rejects_wrongly_shaped_gradients_even_if_broadcastable(factory, bad_shape, batch):
    activation = factory()
    activation.forward(batch[0])
    with pytest.raises(ValueError, match="does not match forward input shape"):
        activation.backward(np.ones(bad_shape))


@pytest.mark.parametrize("factory", ALL)
def test_arguments_are_never_modified(factory, batch):
    x, upstream = batch
    x_copy, upstream_copy = x.copy(), upstream.copy()
    forward_backward(factory, x, upstream)
    np.testing.assert_array_equal(x, x_copy)
    np.testing.assert_array_equal(upstream, upstream_copy)


@pytest.mark.parametrize("factory", ALL)
def test_read_only_arguments_are_accepted(factory, batch):
    """A method that wrote into its argument would raise here."""
    x, upstream = (array.copy() for array in batch)
    x.flags.writeable = False
    upstream.flags.writeable = False
    forward_backward(factory, x, upstream)


@pytest.mark.parametrize("factory", ALL)
def test_output_never_shares_memory_with_the_input(factory, batch):
    x = batch[0]
    assert not np.shares_memory(factory().forward(x), x)


@pytest.mark.parametrize("factory", [p for p in ALL if p.id != "linear"])
def test_gradient_never_shares_memory_with_the_upstream_gradient(factory, batch):
    x, upstream = batch
    _, gradient = forward_backward(factory, x, upstream)
    assert not np.shares_memory(gradient, upstream)


def test_linear_backward_passes_the_upstream_gradient_through_unchanged():
    """Documented exception: Linear returns its (float64) argument itself, no copy needed."""
    upstream = np.array([[1.0, -2.0]])
    activation = Linear()
    activation.forward(np.zeros((1, 2)))
    assert activation.backward(upstream) is upstream


# NumPy may evaluate exp/tanh/... through different (SIMD or scalar) code paths
# for differently laid out arrays, which can differ in the last bit. Where the
# memory layout differs, results are compared with rtol=1e-14 (a few ulps).
LAYOUT_RTOL = 1e-14


@pytest.mark.parametrize("factory", ALL)
def test_non_contiguous_and_fortran_ordered_inputs_give_the_same_result(factory):
    rng = np.random.default_rng(8)
    big = away_from_kinks(rng, (6, 9))
    for view in (big[::2, ::3], big[1:4, 2:5].T, np.asfortranarray(big[:3, :4])):
        upstream = rng.normal(size=view.shape)
        value, gradient = forward_backward(factory, view, np.asfortranarray(upstream))
        reference_value, reference_gradient = forward_backward(factory, np.ascontiguousarray(view), upstream)
        np.testing.assert_allclose(value, reference_value, rtol=LAYOUT_RTOL, atol=0)
        np.testing.assert_allclose(gradient, reference_gradient, rtol=LAYOUT_RTOL, atol=0)


@pytest.mark.parametrize("factory", ALL)
def test_training_flag_changes_nothing(factory, batch):
    x, upstream = batch
    for call in (lambda a: a.forward(x, training=True), lambda a: a.forward(x, True),
                 lambda a: a.forward(x, training=False)):
        activation = factory()
        value = call(activation)
        reference = factory()
        np.testing.assert_array_equal(value, reference.forward(x))
        np.testing.assert_array_equal(activation.backward(upstream), reference.backward(upstream))


@pytest.mark.parametrize("factory", ALL)
def test_forward_is_deterministic(factory, batch):
    activation = factory()
    np.testing.assert_array_equal(activation.forward(batch[0]), activation.forward(batch[0]))


@pytest.mark.parametrize("factory", ALL)
def test_backward_uses_the_most_recent_forward(factory):
    rng = np.random.default_rng(9)
    first, second = away_from_kinks(rng, (5, 3)), away_from_kinks(rng, (2, 3))
    upstream = rng.normal(size=(2, 3))
    reused, fresh = factory(), factory()
    reused.forward(first)
    reused.forward(second)
    fresh.forward(second)
    np.testing.assert_array_equal(reused.backward(upstream), fresh.backward(upstream))
    with pytest.raises(ValueError):           # the old shape (5, 3) is no longer accepted
        reused.backward(np.ones((5, 3)))


@pytest.mark.parametrize("factory", ALL)
def test_backward_can_be_called_repeatedly_with_the_same_result(factory, batch):
    x, upstream = batch
    activation = factory()
    activation.forward(x)
    first = activation.backward(upstream).copy()
    activation.backward(np.ones_like(upstream))
    np.testing.assert_array_equal(activation.backward(upstream), first)


@pytest.mark.parametrize("factory", ALL)
def test_instances_do_not_share_their_caches(factory, batch):
    x, upstream = batch
    first, second, reference = factory(), factory(), factory()
    first.forward(x)
    second.forward(2.0 * x[:1])
    reference.forward(x)
    np.testing.assert_array_equal(first.backward(upstream), reference.backward(upstream))
    with pytest.raises(RuntimeError):
        factory().backward(upstream)


@pytest.mark.parametrize("shape", [(0, 4), (0, 1)])
@pytest.mark.parametrize("factory", ALL)
def test_empty_batch(factory, shape):
    value, gradient = forward_backward(factory, np.zeros(shape))
    assert value.shape == gradient.shape == shape


@pytest.mark.parametrize("shape", [(), (0,), (5,), (2, 3, 4), (1, 1, 1, 1), (2, 1, 3, 1, 2)])
@pytest.mark.parametrize("factory", ELEMENTWISE)
def test_element_wise_activations_accept_any_shape(factory, shape):
    rng = np.random.default_rng(14)
    x, upstream = away_from_kinks(rng, shape), rng.normal(size=shape)
    value, gradient = forward_backward(factory, x, upstream)
    flat_value, flat_gradient = forward_backward(factory, x.reshape(1, -1), upstream.reshape(1, -1))
    assert value.shape == gradient.shape == shape
    np.testing.assert_allclose(value.reshape(1, -1), flat_value, rtol=LAYOUT_RTOL, atol=0)
    np.testing.assert_allclose(gradient.reshape(1, -1), flat_gradient, rtol=LAYOUT_RTOL, atol=0)


@pytest.mark.parametrize("factory", ELEMENTWISE)
def test_element_wise_activations_accept_python_scalars(factory):
    value, gradient = forward_backward(factory, 0.7, 2.0)
    reference_value, reference_gradient = forward_backward(factory, np.array([[0.7]]), np.array([[2.0]]))
    assert value.shape == gradient.shape == ()
    assert value == pytest.approx(reference_value[0, 0], rel=LAYOUT_RTOL, abs=0.0)
    assert gradient == pytest.approx(reference_gradient[0, 0], rel=LAYOUT_RTOL, abs=0.0)


@pytest.mark.parametrize("factory", ELEMENTWISE)
def test_element_wise_activations_treat_every_element_independently(factory):
    rng = np.random.default_rng(15)
    x, upstream = away_from_kinks(rng, (4, 5)), rng.normal(size=(4, 5))
    value, gradient = forward_backward(factory, x, upstream)
    for index in [(0, 0), (1, 3), (3, 4)]:
        single_value, single_gradient = forward_backward(factory, x[index], upstream[index])
        assert value[index] == pytest.approx(single_value, rel=LAYOUT_RTOL, abs=0.0)
        assert gradient[index] == pytest.approx(single_gradient, rel=LAYOUT_RTOL, abs=0.0)


# =============================================================================
# 7. Hyperparameters and class structure
# =============================================================================
def test_default_hyperparameters():
    assert LeakyReLU().alpha == 0.01
    assert ELU().alpha == 1.0


@pytest.mark.parametrize("cls, value", [
    (LeakyReLU, 0), (LeakyReLU, 1), (LeakyReLU, 0.0), (LeakyReLU, 1.0), (LeakyReLU, 0.5),
    (LeakyReLU, np.float32(0.25)), (LeakyReLU, np.int64(1)), (LeakyReLU, 5e-324),
    (ELU, 1), (ELU, 1e-300), (ELU, 1e6), (ELU, np.float16(2.0)), (ELU, np.uint8(3)),
])
def test_valid_alpha_is_stored_as_a_python_float(cls, value):
    for activation in (cls(value), cls(alpha=value)):
        assert activation.alpha == float(value) and type(activation.alpha) is float


@pytest.mark.parametrize("cls, value, error", [
    (LeakyReLU, -0.1, ValueError), (LeakyReLU, -1e-300, ValueError), (LeakyReLU, 1.0000001, ValueError),
    (LeakyReLU, 2, ValueError), (LeakyReLU, float("nan"), ValueError), (LeakyReLU, float("inf"), ValueError),
    (LeakyReLU, float("-inf"), ValueError), (LeakyReLU, 10 ** 400, ValueError),
    (ELU, 0, ValueError), (ELU, 0.0, ValueError), (ELU, -0.0, ValueError), (ELU, -1.0, ValueError),
    (ELU, float("nan"), ValueError), (ELU, float("inf"), ValueError), (ELU, 10 ** 400, ValueError),
] + [(cls, bad, TypeError) for cls in (LeakyReLU, ELU)
     for bad in ("0.5", None, True, False, np.True_, [0.5], np.array(0.5), 1 + 0j, object())])
def test_invalid_alpha_is_rejected_at_construction(cls, value, error):
    with pytest.raises(error, match="alpha"):
        cls(value)


def test_large_elu_alpha_still_gives_finite_values():
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        value, gradient = forward_backward(lambda: ELU(1e300), np.array([[-1000.0, -1.0, 1000.0]]))
    assert np.all(np.isfinite(value)) and np.all(np.isfinite(gradient))


@pytest.mark.parametrize("cls", [Linear, Sigmoid, Tanh, ReLU, SELU, Softplus, Softmax, Swish, GELU])
def test_activations_without_hyperparameters_reject_arguments(cls):
    with pytest.raises(TypeError):
        cls(0.5)
    with pytest.raises(TypeError):
        cls(alpha=0.5)


def test_selu_constants_have_the_published_values():
    assert SELU.ALPHA == SELU_ALPHA and SELU.SCALE == SELU_SCALE
    assert SELU.SCALE * SELU.ALPHA == pytest.approx(1.7580993408473766, rel=1e-15, abs=0.0)


@pytest.mark.parametrize("cls", [Linear, Sigmoid, Tanh, ReLU, LeakyReLU, ELU, SELU, Softplus, Softmax, Swish, GELU])
def test_every_activation_is_an_activation_subclass(cls):
    assert issubclass(cls, Activation)


def test_base_class_hooks_are_abstract():
    with pytest.raises(NotImplementedError):
        Activation().forward(np.zeros((1, 1)))
    with pytest.raises(RuntimeError):         # the failed forward left no cache
        Activation().backward(np.zeros((1, 1)))


def test_custom_activation_only_needs_the_two_hooks_and_inherits_validation():
    class Square(Activation):
        def _forward(self, input_array, training):
            self._cached_input = input_array
            return input_array ** 2

        def _backward(self, upstream_grad):
            return upstream_grad * 2.0 * self._cached_input

    square = Square()
    with pytest.raises(RuntimeError):
        square.backward(np.ones((1, 2)))
    np.testing.assert_array_equal(square.forward([[1, -3]]), [[1.0, 9.0]])
    with pytest.raises(ValueError):
        square.backward(np.ones((2, 1)))
    with pytest.raises(TypeError):
        square.forward([["x"]])
    assert check_activation_gradient(Square(), [[0.5, -1.5]], np.random.default_rng(0)) < GRADIENT_TOLERANCE


def test_stable_sigmoid_accepts_scalars_lists_and_integers_and_rejects_strings():
    assert stable_sigmoid(0) == 0.5 and stable_sigmoid(0).dtype == np.float64
    np.testing.assert_array_equal(stable_sigmoid([0, 0]), [0.5, 0.5])
    with pytest.raises(TypeError):
        stable_sigmoid("0")


def test_stable_sigmoid_does_not_modify_its_input_and_returns_a_new_array():
    x = np.array([-1.0, 0.0, 2.0])
    result = stable_sigmoid(x)
    np.testing.assert_array_equal(x, [-1.0, 0.0, 2.0])
    assert not np.shares_memory(result, x)
