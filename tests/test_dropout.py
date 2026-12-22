"""Tests of Dropout (src/mlkit/neural_network/layers.py).

Sections:
    1. Construction.
    2. Forward: the mask, the scaling, inference mode, the generator.
    3. Backward: the same mask, finite differences.
    4. The layer contract: shapes, types, call order, no_grad, no in-place changes.
    5. In networks: Network, Module, fit and predict.
"""

import numpy as np
import pytest

from gradcheck import numerical_gradient, relative_error
from mlkit.data import DataLoader
from mlkit.losses import MSE
from mlkit.neural_network.activations import ReLU
from mlkit.neural_network.layers import Dense, Dropout
from mlkit.neural_network.module import Module, no_grad
from mlkit.neural_network.network import Network
from mlkit.neural_network.training import evaluate, fit, predict
from mlkit.optimizers import SGD


def rng(seed=0):
    return np.random.default_rng(seed)


def dropout(rate=0.5, seed=0):
    return Dropout(rate, random_generator=rng(seed))


# =============================================================================
# 1. Construction
# =============================================================================
@pytest.mark.parametrize("rate", [0, 0.0, 0.2, np.float32(0.5), 0.999])
def test_valid_rates_are_stored_as_python_floats(rate):
    layer = dropout(rate)
    assert type(layer.rate) is float and layer.rate == rate
    assert layer.parameters == ()


@pytest.mark.parametrize("rate, error", [
    (1, ValueError), (1.0, ValueError), (-0.1, ValueError), (50, ValueError), (np.nan, ValueError),
    (np.inf, ValueError), (True, TypeError), ("0.5", TypeError), (None, TypeError), ([0.5], TypeError)])
def test_invalid_rates_are_rejected(rate, error):
    with pytest.raises(error, match="rate must be"):
        dropout(rate)


@pytest.mark.parametrize("bad", [None, 0, np.random.RandomState(0), np.random])
def test_random_generator_must_be_a_generator(bad):
    with pytest.raises(TypeError, match="random_generator must be"):
        Dropout(0.5, random_generator=bad)


def test_random_generator_is_required_and_keyword_only():
    with pytest.raises(TypeError):
        Dropout(0.5)
    with pytest.raises(TypeError):
        Dropout(0.5, rng())


def test_repr():
    assert repr(dropout(0.25)) == "Dropout(rate=0.25)"


# =============================================================================
# 2. Forward
# =============================================================================
@pytest.mark.parametrize("rate", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("shape", [(4, 6), (5,), (2, 3, 4), ()])
def test_forward_matches_the_formula(rate, shape):
    X = rng(1).normal(size=shape)
    kept = rng(7).random(shape) >= rate
    np.testing.assert_array_equal(dropout(rate, seed=7).forward(X, training=True),
                                  np.where(kept, X / (1 - rate), 0.0))


@pytest.mark.parametrize("rate", [0.1, 0.5, 0.8])
def test_fraction_of_dropped_elements_and_the_mean(rate):
    """`rate` is the probability of dropping, and the expected output is the input."""
    n = 200_000
    output = dropout(rate).forward(np.ones((n, 1)), training=True)
    deviation = np.sqrt(rate * (1 - rate) / n)
    assert abs(np.mean(output == 0.0) - rate) < 5 * deviation
    assert abs(output.mean() - 1.0) < 5 * deviation / (1 - rate)
    np.testing.assert_allclose(np.unique(output), [0.0, 1 / (1 - rate)])


def test_every_element_has_its_own_draw():
    dropped = dropout(0.5).forward(np.ones((40, 30)), training=True) == 0
    assert len(np.unique(dropped, axis=0)) == 40        # rows differ
    assert len(np.unique(dropped, axis=1).T) == 30      # columns differ


def test_every_training_pass_draws_a_new_mask():
    layer, X = dropout(), np.ones((10, 10))
    assert np.any(layer.forward(X, training=True) != layer.forward(X, training=True))


def test_same_seed_gives_the_same_masks():
    X = np.ones((10, 10))
    first, second, other = dropout(seed=3), dropout(seed=3), dropout(seed=4)
    for _ in range(3):
        output = first.forward(X, training=True)
        np.testing.assert_array_equal(output, second.forward(X, training=True))
        assert np.any(output != other.forward(X, training=True))


def test_inference_is_the_identity_and_the_default():
    layer, X = dropout(0.9), rng(1).normal(size=(6, 5))
    np.testing.assert_array_equal(layer.forward(X), X)
    np.testing.assert_array_equal(layer.forward(X, training=False), X)


@pytest.mark.parametrize("rate, training", [(0.5, False), (0.0, False), (0.0, True)])
def test_identity_passes_draw_nothing(rate, training):
    generator = rng(2)
    layer, X = Dropout(rate, random_generator=generator), np.ones((3, 4))
    np.testing.assert_array_equal(layer.forward(X, training=training), X)
    assert generator.bit_generator.state == rng(2).bit_generator.state


def test_global_random_state_is_not_touched():
    before = np.random.get_state()[1].copy()
    dropout().forward(np.ones((5, 5)), training=True)
    np.testing.assert_array_equal(np.random.get_state()[1], before)


def test_dropped_elements_are_zero_even_for_nan_and_infinity():
    X = np.tile([np.nan, np.inf, -np.inf, 1.0], (50, 1))
    kept = rng(0).random(X.shape) >= 0.5
    output = dropout().forward(X, training=True)
    assert np.all(output[~kept] == 0.0)
    np.testing.assert_array_equal(output[kept], (X / 0.5)[kept])


# =============================================================================
# 3. Backward
# =============================================================================
def test_backward_uses_the_mask_and_the_scale_of_forward():
    layer, G = dropout(0.2), rng(1).normal(size=(6, 5))
    factors = layer.forward(np.ones((6, 5)), training=True)      # m / (1 - rate)
    np.testing.assert_allclose(layer.backward(G), G * factors, rtol=1e-15)
    np.testing.assert_array_equal(layer.backward(G), layer.backward(G))


def test_backward_uses_the_most_recent_forward():
    layer, X, G = dropout(), np.ones((8, 8)), np.ones((8, 8))
    layer.forward(X, training=True)
    second = layer.forward(X, training=True)
    np.testing.assert_array_equal(layer.backward(G), second)
    layer.forward(X)                                             # inference: identity
    np.testing.assert_array_equal(layer.backward(G), G)


@pytest.mark.parametrize("training", [False, True])
def test_gradients_match_finite_differences(training):
    """The mask is fixed by resetting the generator before every forward pass."""
    generator = rng(5)
    dense = Dense(4, 6, random_generator=generator)
    network = Network([dense, Dropout(0.4, random_generator=generator),
                       Dense(6, 2, random_generator=generator)])
    X, Y, loss = rng(1).normal(size=(5, 4)), rng(2).normal(size=(5, 2)), MSE()
    state = generator.bit_generator.state

    def forward(inputs):
        generator.bit_generator.state = state
        return network.forward(inputs, training=training)

    outputs = forward(X)
    gradient = network.backward(loss.gradient(Y, outputs))
    numerical = numerical_gradient(lambda inputs: loss.value(Y, forward(inputs)), X)
    assert relative_error(gradient, numerical) < 1e-7


# =============================================================================
# 4. The layer contract
# =============================================================================
@pytest.mark.parametrize("bad", [1, 0, "yes", None])
def test_training_must_be_a_bool_and_a_failed_call_draws_nothing(bad):
    generator = rng(2)
    layer = Dropout(0.5, random_generator=generator)
    for X, training in [(np.ones((2, 2)), bad), (["a"], True)]:
        with pytest.raises(TypeError):
            layer.forward(X, training=training)
    assert generator.bit_generator.state == rng(2).bit_generator.state


def test_a_failed_forward_keeps_the_previous_mask():
    layer, X = dropout(), np.ones((8, 8))
    output = layer.forward(X, training=True)
    with pytest.raises(RuntimeWarning):                          # 1.7e308 / 0.5 overflows
        layer.forward(np.full((8, 8), 1.7e308), training=True)
    np.testing.assert_array_equal(layer.backward(X), output)


def test_backward_needs_a_forward_and_the_right_shape():
    layer = dropout()
    with pytest.raises(RuntimeError, match="before forward"):
        layer.backward(np.ones((2, 3)))
    layer.forward(np.ones((2, 3)), training=True)
    for shape in [(3,), (1, 3), (3, 2)]:
        with pytest.raises(ValueError, match="does not match"):
            layer.backward(np.ones(shape))


def test_no_grad_with_training_still_drops_but_keeps_nothing():
    """Several such passes show how certain a network is (Monte Carlo dropout)."""
    layer, X = dropout(seed=3), np.ones((10, 10))
    with no_grad():
        output = layer.forward(X, training=True)
    np.testing.assert_array_equal(output, dropout(seed=3).forward(X, training=True))
    assert layer._kept is None
    with pytest.raises(RuntimeError, match="outside no_grad"):
        layer.backward(X)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("rate", [0.0, 0.5])
def test_arguments_are_not_modified_or_shared(rate, training):
    X, G = np.ones((4, 5)), np.full((4, 5), 2.0)
    X.flags.writeable = G.flags.writeable = False
    layer = dropout(rate)
    output = layer.forward(X, training=training)
    layer.backward(G)
    assert output.dtype == np.float64 and not np.shares_memory(output, X)
    assert np.all(X == 1.0) and np.all(G == 2.0)


def test_lists_and_empty_batches_are_accepted():
    layer = dropout()
    assert layer.forward([[1, 2], [3, 4]], training=True).shape == (2, 2)
    assert layer.forward(np.ones((0, 3)), training=True).shape == (0, 3)
    assert layer.backward(np.ones((0, 3))).shape == (0, 3)


# =============================================================================
# 5. In networks
# =============================================================================
def make_network(seed=0, rate=0.5):
    generator = rng(seed)
    return Network([Dense(3, 16, random_generator=generator), ReLU(),
                    Dropout(rate, random_generator=generator), Dense(16, 1, random_generator=generator)])


def test_a_layer_used_twice_in_a_module_keeps_both_masks():
    class Twice(Module):
        def __init__(self):
            self.dropout = dropout(0.5, seed=9)

        def forward(self, x):
            return self.dropout(self.dropout(x))

    shape = (20, 20)
    generator = rng(9)
    first, second = generator.random(shape) >= 0.5, generator.random(shape) >= 0.5
    network = Twice()
    np.testing.assert_array_equal(network(np.ones(shape), training=True), 4.0 * (first & second))
    np.testing.assert_array_equal(network.backward(np.ones(shape)), 4.0 * (first & second))


def test_fit_drops_while_training_but_predict_and_evaluate_do_not():
    X = rng(1).normal(size=(40, 3))
    y = X.sum(axis=1, keepdims=True)

    def train(rate):
        network = make_network(rate=rate)
        history = fit(network, MSE(), SGD(network.parameters, 0.01), DataLoader(X, y, 8, random_generator=rng(4)),
                      epochs=3, validation_data=(X, y))
        return network, history

    network, history = train(0.5)
    assert history == train(0.5)[1]                             # reproducible
    assert history != train(0.0)[1]                              # dropout was active
    outputs = predict(network, X)
    layers = network.layers
    np.testing.assert_array_equal(outputs, layers[3].forward(layers[1].forward(layers[0].forward(X))))
    assert evaluate(network, MSE(), X, y)["loss"] == history["val_loss"][-1]
