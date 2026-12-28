"""Tests of src/mlkit/regularizers.py and of its use in Parameter, Dense and fit.

Sections:
    1. L1 and L2: values, gradients, arguments.
    2. penalty and add_penalty_gradients.
    3. Parameter and Dense.
    4. fit.
"""

import numpy as np
import pytest

from gradcheck import numerical_gradient, relative_error
from mlkit.data import DataLoader
from mlkit.losses import MSE
from mlkit.neural_network.activations import Tanh
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.module import Module
from mlkit.neural_network.network import Network
from mlkit.neural_network.training import evaluate, fit
from mlkit.optimizers import SGD
from mlkit.parameter import Parameter
from mlkit.regularizers import L1, L2, add_penalty_gradients, penalty


def rng(seed=0):
    return np.random.default_rng(seed)


# =============================================================================
# 1. L1 and L2
# =============================================================================
def test_hand_example():
    W = [[1.0, -2.0], [0.0, 3.0]]
    assert L2(0.5).value(W) == 0.25 * 14
    np.testing.assert_array_equal(L2(0.5).gradient(W), [[0.5, -1.0], [0.0, 1.5]])
    assert L1(0.5).value(W) == 0.5 * 6
    np.testing.assert_array_equal(L1(0.5).gradient(W), [[0.5, -0.5], [0.0, 0.5]])


@pytest.mark.parametrize("regularizer", [L1(0.3), L2(0.3)], ids=repr)
@pytest.mark.parametrize("shape", [(3, 4), (5,), (2, 3, 2), (1, 1)])
def test_gradients_match_finite_differences(regularizer, shape):
    W = rng(1).normal(size=shape)
    W += 0.1 * np.sign(W)                       # away from the kink of |w| at 0
    assert relative_error(regularizer.gradient(W), numerical_gradient(regularizer.value, W)) < 1e-7


@pytest.mark.parametrize("kind", [L1, L2])
def test_values_are_floats_and_gradients_new_arrays(kind):
    W = np.ones((2, 3))
    W.flags.writeable = False
    regularizer = kind(1.0)
    assert type(regularizer.value(W)) is float
    assert not np.shares_memory(regularizer.gradient(W), W)
    assert kind(0).value(W) == 0.0 and np.all(kind(0).gradient(W) == 0.0)


@pytest.mark.parametrize("kind", [L1, L2])
@pytest.mark.parametrize("bad, error", [(-1e-9, ValueError), (np.nan, ValueError), (np.inf, ValueError),
                                        (True, TypeError), ("0.1", TypeError), (None, TypeError)])
def test_invalid_strengths_are_rejected(kind, bad, error):
    with pytest.raises(error, match="strength must be"):
        kind(bad)


@pytest.mark.parametrize("kind", [L1, L2])
def test_weights_must_be_real_and_strength_is_read_only(kind):
    for method in (kind(0.1).value, kind(0.1).gradient):
        with pytest.raises(TypeError, match="weights"):
            method(["a"])
    with pytest.raises(AttributeError):
        kind(0.1).strength = 1.0
    assert repr(kind(0.1)) == f"{kind.__name__}(strength=0.1)"


# =============================================================================
# 2. penalty and add_penalty_gradients
# =============================================================================
def three_parameters():
    parameters = [Parameter([1.0, -2.0], "a", L2(0.5)), Parameter([3.0], "b"), Parameter([-4.0], "c", L1(0.25))]
    for parameter in parameters:
        parameter.grad = np.full(parameter.shape, 10.0)
    return parameters


def test_penalty_sums_the_regularized_parameters():
    assert penalty(three_parameters()) == 0.25 * 5 + 0.25 * 4
    assert penalty([Parameter([3.0], "b")]) == 0.0 and penalty([]) == 0.0


def test_penalty_gradients_are_added_to_the_data_gradients():
    a, b, c = parameters = three_parameters()
    before = [parameter.grad for parameter in parameters]
    add_penalty_gradients(iter(parameters))
    np.testing.assert_array_equal(a.grad, [10.5, 9.0])
    np.testing.assert_array_equal(b.grad, [10.0])
    np.testing.assert_array_equal(c.grad, [9.75])
    assert all(np.all(gradient == 10.0) for gradient in before)     # earlier arrays untouched
    np.testing.assert_array_equal(a.value, [1.0, -2.0])


def test_a_missing_gradient_raises_and_changes_nothing():
    a, b, c = parameters = three_parameters()
    b.grad = None                               # not regularized: does not matter
    add_penalty_gradients(parameters)
    c.grad, before = None, a.grad
    with pytest.raises(RuntimeError, match="'c' has no gradient"):
        add_penalty_gradients(parameters)
    assert a.grad is before


# =============================================================================
# 3. Parameter and Dense
# =============================================================================
def test_parameter_stores_the_regularizer_read_only():
    regularizer = L2(0.1)
    parameter = Parameter([1.0], "w", regularizer)
    assert parameter.regularizer is regularizer and Parameter([1.0], "w").regularizer is None
    with pytest.raises(AttributeError):
        parameter.regularizer = None


class OnlyGradient:
    def gradient(self, weights):
        return weights


@pytest.mark.parametrize("bad", [OnlyGradient(), L2, 1e-4, "l2", [L2(0.1)], object()])
def test_invalid_regularizers_are_rejected(bad):
    with pytest.raises(TypeError, match="regularizer must be"):
        Parameter([1.0], "w", bad)
    with pytest.raises(TypeError, match="regularizer must be"):
        Dense(2, 3, random_generator=rng(), weight_regularizer=bad)


def test_dense_penalizes_the_weights_and_not_the_bias():
    regularizer = L2(0.1)
    layer = Dense(2, 3, random_generator=rng(), weight_regularizer=regularizer)
    assert layer.weights.regularizer is regularizer and layer.bias.regularizer is None
    assert Dense(2, 3, random_generator=rng()).weights.regularizer is None


def test_an_own_regularizer_needs_only_value_and_gradient():
    class Target:
        """Pulls the weights toward 1 instead of 0."""
        def value(self, weights):
            return 0.5 * float(np.sum((weights - 1) ** 2))

        def gradient(self, weights):
            return weights - 1

    parameter = Parameter([3.0], "w", Target())
    parameter.grad = [0.0]
    add_penalty_gradients([parameter])
    assert penalty([parameter]) == 2.0 and parameter.grad[0] == 2.0


# =============================================================================
# 4. fit
# =============================================================================
def data(n_samples=20):
    X = rng(1).normal(size=(n_samples, 3))
    return X, np.sin(X @ rng(2).normal(size=(3, 2)))


def make_network(first=None, second=None):
    generator = rng(3)
    return Network([Dense(3, 5, random_generator=generator, weight_regularizer=first), Tanh(),
                    Dense(5, 2, random_generator=generator, weight_regularizer=second)])


class Shared(Module):
    """The same regularized weights at two places."""

    def __init__(self):
        self.inner = Dense(3, 3, random_generator=rng(3), weight_regularizer=L2(0.3))
        self.output = Dense(3, 2, random_generator=rng(4), weight_regularizer=L1(0.2))

    def forward(self, x):
        return self.output(self.inner(self.inner(x)))


@pytest.mark.parametrize("make", [lambda: make_network(L2(0.3), L1(0.2)), Shared], ids=["network", "shared"])
def test_the_gradient_is_that_of_loss_plus_penalty(make):
    network, loss, (X, Y) = make(), MSE(), data()
    network.backward(loss.gradient(Y, network.forward(X)))
    add_penalty_gradients(network.parameters)
    gradients = [parameter.grad for parameter in network.parameters]
    for parameter, gradient in zip(network.parameters, gradients):
        value = parameter.value

        def objective(candidate):
            parameter.value = candidate
            return loss.value(Y, network.forward(X)) + penalty(network.parameters)

        assert relative_error(gradient, numerical_gradient(objective, value)) < 1e-6
        parameter.value = value


def test_fit_matches_a_hand_written_loop():
    X, Y = data()
    network, reference, loss = make_network(L2(0.1), L1(0.05)), make_network(), MSE()
    history = fit(network, loss, SGD(network.parameters, 0.1), DataLoader(X, Y, 8), epochs=3)

    first, second = reference.layers[0].weights, reference.layers[2].weights
    losses, penalties = [], []
    for _ in range(3):
        epoch_loss = epoch_penalty = 0.0
        for start in (0, 8, 16):                # batches of 8, 8 and 4 rows
            X_batch, Y_batch = X[start:start + 8], Y[start:start + 8]
            outputs = reference.forward(X_batch)
            epoch_loss += loss.value(Y_batch, outputs) * len(X_batch) / 20
            epoch_penalty += (0.05 * np.sum(first.value ** 2) + 0.05 * np.sum(np.abs(second.value))) * len(X_batch) / 20
            reference.backward(loss.gradient(Y_batch, outputs))
            for parameter in reference.parameters:
                gradient = parameter.grad
                if parameter is first:
                    gradient = gradient + 0.1 * parameter.value
                if parameter is second:
                    gradient = gradient + 0.05 * np.sign(parameter.value)
                parameter.value = parameter.value - 0.1 * gradient
        losses.append(epoch_loss)
        penalties.append(epoch_penalty)

    for actual, expected in zip(network.parameters, reference.parameters):
        np.testing.assert_allclose(actual.value, expected.value, rtol=1e-12)
    np.testing.assert_allclose(history["loss"], losses, rtol=1e-12)
    np.testing.assert_allclose(history["penalty"], penalties, rtol=1e-12)


def test_history_has_a_penalty_only_with_regularized_weights(capsys):
    X, Y = data()
    network = make_network(second=L2(0.1))
    history = fit(network, MSE(), SGD(network.parameters, 0.1), X, Y, epochs=2, random_generator=rng(),
                  validation_data=(X, Y), verbose=True)
    assert list(history) == ["loss", "penalty", "val_loss"]
    assert "penalty" in capsys.readouterr().out
    assert history["val_loss"][-1] == evaluate(network, MSE(), X, Y)["loss"] == MSE().value(Y, network.forward(X))
    network = make_network()
    assert list(fit(network, MSE(), SGD(network.parameters, 0.1), X, Y, epochs=1, random_generator=rng())) == ["loss"]


def test_strength_zero_changes_nothing():
    X, Y = data()
    results = []
    for regularizer in (None, L2(0.0), L1(0.0)):
        network = make_network(regularizer, regularizer)
        fit(network, MSE(), SGD(network.parameters, 0.1), X, Y, epochs=2, random_generator=rng())
        results.append(network.layers[0].weights.value)
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


def test_ridge_regression_reaches_the_closed_form():
    """min 1/N ||XW - Y||^2 + s/2 ||W||^2 without a bias: (2/N X^T X + s I) W = 2/N X^T Y."""
    X = rng(5).normal(size=(30, 3))
    X = np.vstack([X, -X])                      # odd data: the optimal bias is 0
    Y = X @ np.array([[1.0], [-2.0], [0.5]])
    layer = Dense(3, 1, random_generator=rng(), weight_regularizer=L2(0.5))
    fit(Network([layer]), MSE(), SGD(layer.parameters, 0.1), X, Y, epochs=400, batch_size=60, random_generator=rng())
    n = len(X)
    expected = np.linalg.solve(2 / n * X.T @ X + 0.5 * np.eye(3), 2 / n * X.T @ Y)
    np.testing.assert_allclose(layer.weights.value, expected, rtol=1e-9)
    np.testing.assert_allclose(layer.bias.value, 0.0, atol=1e-9)


def test_an_exploding_penalty_is_reported_as_divergence():
    """The data loss stays 0 here; only the penalty shows the explosion."""
    layer = Dense(1, 1, random_generator=rng(), weight_regularizer=L2(1e200))
    X = np.zeros((4, 1))
    with pytest.raises(RuntimeError, match="training diverged in epoch 2"):
        fit(Network([layer]), MSE(), SGD(layer.parameters, 1.0), X, X, epochs=5, batch_size=4, random_generator=rng())
