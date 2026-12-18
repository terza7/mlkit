"""Gradient checks of whole networks: layers, activations and losses composed.

Each unit was checked on its own in its test file; these tests check the
composition. A network is a plain list of layers here (forward in order,
backward in reverse). The helper `check_network_gradients` compares the
gradient with respect to the input and to every parameter with finite
differences.

Sections:
    1. Six architectures x three seeds against finite differences.
    2. Closed forms: linear, logistic and softmax regression.
    3. Network-level properties of the averaging convention.
    4. The helper detects broken layers.
"""

import numpy as np
import pytest

from gradcheck import check_network_gradients
from mlkit.losses import (
    MSE, BinaryCrossentropy, CategoricalCrossentropy, Huber, SparseCategoricalCrossentropy,
)
from mlkit.neural_network.activations import (
    ELU, GELU, SELU, LeakyReLU, Linear, ReLU, Sigmoid, Softmax, Softplus, Swish, Tanh,
)
from mlkit.neural_network.initializers import HeNormal, LeCunNormal, RandomNormal
from mlkit.neural_network.layers import Dense

GRADIENT_TOLERANCE = 1e-7
SEEDS = [0, 1, 2]


def dense(generator, input_dim, output_dim, initializer=None):
    """Dense layer with a random (non-zero) bias, so every bias gradient is exercised."""
    return Dense(input_dim, output_dim, random_generator=generator, weight_initializer=initializer,
                 bias_initializer=RandomNormal(0.0, 0.3))


def one_hot(labels, n_classes):
    return np.eye(n_classes)[labels]


# Each builder returns (layers, loss, inputs, targets) for one seed.
def tanh_softmax_cce(seed):
    g = np.random.default_rng(seed)
    layers = [dense(g, 4, 6), Tanh(), dense(g, 6, 3), Softmax()]
    return layers, CategoricalCrossentropy(), g.normal(size=(5, 4)), g.dirichlet(np.ones(3), size=5)


def deep_relu_mse(seed):
    g = np.random.default_rng(seed)
    layers = [dense(g, 3, 8, HeNormal()), ReLU(), dense(g, 8, 8, HeNormal()), ReLU(),
              dense(g, 8, 8, HeNormal()), ReLU(), dense(g, 8, 2, HeNormal())]
    return layers, MSE(), g.normal(size=(6, 3)), g.normal(size=(6, 2))


def six_layer_sigmoid_bce(seed):
    g = np.random.default_rng(seed)
    sizes = [4, 5, 5, 5, 5, 5, 2]
    layers = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        layers += [dense(g, fan_in, fan_out), Sigmoid()]
    return layers, BinaryCrossentropy(), g.normal(size=(5, 4)), g.integers(0, 2, size=(5, 2)).astype(float)


def gelu_swish_sparse_cce(seed):
    g = np.random.default_rng(seed)
    layers = [dense(g, 3, 7), GELU(), dense(g, 7, 5), Swish(), dense(g, 5, 4), Softmax()]
    return layers, SparseCategoricalCrossentropy(), g.normal(size=(6, 3)), g.integers(0, 4, size=6)


def selu_elu_leaky_huber(seed):
    g = np.random.default_rng(seed)
    layers = [dense(g, 5, 6, LeCunNormal()), SELU(), dense(g, 6, 6), ELU(0.7), dense(g, 6, 4),
              LeakyReLU(0.2), dense(g, 4, 3), Linear()]
    # Targets of scale 3: some residuals exceed delta = 0.5, some do not.
    return layers, Huber(0.5), g.normal(size=(7, 5)), 3.0 * g.normal(size=(7, 3))


def softplus_linear_regression(seed):
    g = np.random.default_rng(seed)
    layers = [dense(g, 2, 4), Softplus(), dense(g, 4, 1)]
    return layers, MSE(), g.normal(size=(8, 2)), g.normal(size=(8, 1))


ARCHITECTURES = [pytest.param(builder, id=builder.__name__) for builder in (
    tanh_softmax_cce, deep_relu_mse, six_layer_sigmoid_bce, gelu_swish_sparse_cce,
    selu_elu_leaky_huber, softplus_linear_regression,
)]

# The six sigmoid layers shrink the gradient by up to 1/4 each (vanishing gradients):
# the first-layer gradients are ~1e-5 while the rounding error of a central
# difference is ~u |L| / eps ~ 1e-11 per element, a relative error of a few 1e-7.
# This is the finite-difference estimate reaching its precision, not a bug.
TOLERANCE = {"six_layer_sigmoid_bce": 1e-6}


def run(layers, inputs):
    output = inputs
    for layer in layers:
        output = layer.forward(output)
    return output


def backprop(layers, loss, inputs, targets):
    """Forward, loss gradient, backward; returns dL/dX."""
    gradient = loss.gradient(targets, run(layers, inputs))
    for layer in reversed(layers):
        gradient = layer.backward(gradient)
    return gradient


def all_parameters(layers):
    return [p for layer in layers for p in getattr(layer, "parameters", ())]


# =============================================================================
# 1. Architectures against finite differences
# =============================================================================
@pytest.mark.parametrize("builder", ARCHITECTURES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_gradient_of_the_network_matches_finite_differences(builder, seed):
    errors = check_network_gradients(*builder(seed))
    worst = max(errors, key=errors.get)
    tolerance = TOLERANCE.get(builder.__name__, GRADIENT_TOLERANCE)
    assert errors[worst] < tolerance, f"{worst}: {errors[worst]:.2e}"


@pytest.mark.parametrize("seed", SEEDS)
def test_gradients_vanish_through_a_deep_sigmoid_network(seed):
    """Why the deep sigmoid network needs a looser tolerance: sigmoid' <= 1/4 per layer."""
    layers, loss, inputs, targets = six_layer_sigmoid_bce(seed)
    backprop(layers, loss, inputs, targets)
    norms = [np.linalg.norm(layer.bias.grad) for layer in layers if isinstance(layer, Dense)]
    assert all(earlier < later for earlier, later in zip(norms, norms[1:]))
    assert norms[0] < norms[-1] / 100


@pytest.mark.parametrize("builder", ARCHITECTURES)
def test_every_parameter_and_the_input_are_checked(builder):
    layers, loss, inputs, targets = builder(0)
    errors = check_network_gradients(layers, loss, inputs, targets)
    expected = {"input"} | {f"{i}.{name}" for i, layer in enumerate(layers) if isinstance(layer, Dense)
                            for name in ("weights", "bias")}
    assert set(errors) == expected


@pytest.mark.parametrize("builder", ARCHITECTURES)
def test_checking_restores_every_parameter_value(builder):
    layers, loss, inputs, targets = builder(1)
    before = [p.value for p in all_parameters(layers)]
    check_network_gradients(layers, loss, inputs, targets)
    for parameter, value in zip(all_parameters(layers), before):
        np.testing.assert_array_equal(parameter.value, value)


@pytest.mark.parametrize("builder", ARCHITECTURES)
def test_a_small_gradient_step_decreases_the_loss(builder):
    layers, loss, inputs, targets = builder(2)
    backprop(layers, loss, inputs, targets)
    before = loss.value(targets, run(layers, inputs))
    for parameter in all_parameters(layers):
        parameter.value = parameter.value - 1e-3 * parameter.grad
    assert loss.value(targets, run(layers, inputs)) < before


@pytest.mark.parametrize("builder", ARCHITECTURES)
def test_gradient_step_decrease_matches_the_first_order_prediction(builder):
    """L(theta - eta g) = L(theta) - eta ||g||^2 + O(eta^2): the decrease agrees to first order."""
    layers, loss, inputs, targets = builder(0)
    backprop(layers, loss, inputs, targets)
    before = loss.value(targets, run(layers, inputs))
    squared_norm = sum(np.sum(p.grad ** 2) for p in all_parameters(layers))
    eta = 1e-5
    for parameter in all_parameters(layers):
        parameter.value = parameter.value - eta * parameter.grad
    decrease = before - loss.value(targets, run(layers, inputs))
    assert decrease == pytest.approx(eta * squared_norm, rel=1e-2)


# =============================================================================
# 2. Closed forms
# =============================================================================
@pytest.mark.parametrize("seed", SEEDS)
def test_linear_regression_gradient_closed_form(seed):
    """Dense + MSE: dW = (2/M) X^T R, db = (2/M) sum_rows(R), R = XW + b - Y."""
    g = np.random.default_rng(seed)
    layer = dense(g, 4, 2)
    X, Y = g.normal(size=(9, 4)), g.normal(size=(9, 2))
    input_gradient = backprop([layer], MSE(), X, Y)
    W, b = layer.weights.value, layer.bias.value
    residual = X @ W + b - Y
    np.testing.assert_allclose(layer.weights.grad, 2 / 18 * X.T @ residual, rtol=1e-13)
    np.testing.assert_allclose(layer.bias.grad, 2 / 18 * residual.sum(axis=0), rtol=1e-13)
    np.testing.assert_allclose(input_gradient, 2 / 18 * residual @ W.T, rtol=1e-13)


@pytest.mark.parametrize("seed", SEEDS)
def test_logistic_regression_gradient_closed_form(seed):
    """Dense + Sigmoid + BCE: dW = X^T (P - Y) / M."""
    g = np.random.default_rng(seed)
    layers = [dense(g, 3, 2), Sigmoid()]
    X, Y = g.normal(size=(8, 3)), g.integers(0, 2, size=(8, 2)).astype(float)
    backprop(layers, BinaryCrossentropy(), X, Y)
    P = run(layers, X)
    np.testing.assert_allclose(layers[0].weights.grad, X.T @ (P - Y) / 16, rtol=1e-11)
    np.testing.assert_allclose(layers[0].bias.grad, (P - Y).sum(axis=0) / 16, rtol=1e-11)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("sparse", [False, True], ids=["one_hot", "sparse"])
def test_softmax_regression_gradient_closed_form(seed, sparse):
    """Dense + Softmax + CCE: dW = X^T (P - Y) / N."""
    g = np.random.default_rng(seed)
    layers = [dense(g, 4, 3), Softmax()]
    X, labels = g.normal(size=(7, 4)), g.integers(0, 3, size=7)
    Y = one_hot(labels, 3)
    loss = SparseCategoricalCrossentropy() if sparse else CategoricalCrossentropy()
    backprop(layers, loss, X, labels if sparse else Y)
    P = run(layers, X)
    np.testing.assert_allclose(layers[0].weights.grad, X.T @ (P - Y) / 7, rtol=1e-11, atol=1e-16)
    np.testing.assert_allclose(layers[0].bias.grad, (P - Y).sum(axis=0) / 7, rtol=1e-11, atol=1e-16)


# =============================================================================
# 3. Averaging convention at the network level
# =============================================================================
@pytest.mark.parametrize("builder", ARCHITECTURES)
def test_duplicating_the_batch_leaves_the_parameter_gradients_unchanged(builder):
    """The mean loss of [X; X] equals that of X, so its parameter gradients are equal too."""
    layers, loss, inputs, targets = builder(0)
    backprop(layers, loss, inputs, targets)
    single = [p.grad for p in all_parameters(layers)]
    doubled_targets = np.concatenate([np.asarray(targets)] * 2, axis=0)
    backprop(layers, loss, np.vstack([inputs, inputs]), doubled_targets)
    for parameter, gradient in zip(all_parameters(layers), single):
        np.testing.assert_allclose(parameter.grad, gradient, rtol=1e-12, atol=1e-17)


@pytest.mark.parametrize("builder", ARCHITECTURES)
def test_batch_gradient_is_the_mean_of_single_sample_gradients(builder):
    layers, loss, inputs, targets = builder(1)
    targets = np.asarray(targets)
    n = len(inputs)
    backprop(layers, loss, inputs, targets)
    batch = [p.grad for p in all_parameters(layers)]
    totals = [np.zeros_like(g) for g in batch]
    for i in range(n):
        backprop(layers, loss, inputs[i:i + 1], targets[i:i + 1])
        totals = [t + p.grad for t, p in zip(totals, all_parameters(layers))]
    for gradient, total in zip(batch, totals):
        np.testing.assert_allclose(gradient, total / n, rtol=1e-11, atol=1e-16)


# =============================================================================
# 4. Broken layers are detected
# =============================================================================
class _DenseThatAlsoAverages(Dense):
    """Divides the parameter gradients by the batch size, on top of the loss doing it."""

    def backward(self, upstream_grad):
        input_gradient = super().backward(upstream_grad)
        batch_size = len(self._input)
        self.weights.grad = self.weights.grad / batch_size
        self.bias.grad = self.bias.grad / batch_size
        return input_gradient


class _DenseWithoutBiasGradient(Dense):
    def backward(self, upstream_grad):
        input_gradient = super().backward(upstream_grad)
        self.bias.grad = np.zeros(self.output_dim)
        return input_gradient


class _DenseWithWrongInputGradient(Dense):
    def backward(self, upstream_grad):
        return 0.5 * super().backward(upstream_grad)


class _TanhWithSigmoidDerivative(Tanh):
    def _backward(self, upstream_grad):
        return upstream_grad * self._cached_output * (1.0 - self._cached_output)


def two_layer_network(first_class, activation, seed=0):
    g = np.random.default_rng(seed)
    first = first_class(3, 4, random_generator=g, bias_initializer=RandomNormal(0.0, 0.3))
    return [first, activation, dense(g, 4, 2)], MSE(), g.normal(size=(6, 3)), g.normal(size=(6, 2))


@pytest.mark.parametrize("broken_class, broken_keys", [
    (_DenseThatAlsoAverages, {"0.weights", "0.bias"}),
    (_DenseWithoutBiasGradient, {"0.bias"}),
    (_DenseWithWrongInputGradient, {"input"}),
], ids=["also_averages", "no_bias_gradient", "wrong_input_gradient"])
def test_a_broken_dense_layer_is_detected_exactly_where_it_is_wrong(broken_class, broken_keys):
    errors = check_network_gradients(*two_layer_network(broken_class, Tanh()))
    failing = {key for key, error in errors.items() if error > 1e-2}
    assert failing == broken_keys


def test_a_wrong_activation_derivative_breaks_everything_before_it():
    errors = check_network_gradients(*two_layer_network(Dense, _TanhWithSigmoidDerivative()))
    failing = {key for key, error in errors.items() if error > 1e-2}
    assert failing == {"input", "0.weights", "0.bias"}   # layer 2 lies after the activation


def test_a_correct_network_has_tiny_errors_everywhere():
    errors = check_network_gradients(*two_layer_network(Dense, Tanh()))
    assert max(errors.values()) < GRADIENT_TOLERANCE
