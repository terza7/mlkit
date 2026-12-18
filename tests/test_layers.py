"""Tests of src/mlkit/neural_network/layers.py (Dense).

Sections:
    1. Construction: sizes, generator, initializers, parameters.
    2. Forward and backward against hand-computed values and closed forms.
    3. Gradients against finite differences (input, weights, bias).
    4. Properties of the gradients: batch sums, overwriting, linearity.
    5. The layer contract: shapes, types, call order, caching, no in-place changes.
"""

import numpy as np
import pytest

from gradcheck import check_parameter_gradient, numerical_gradient, relative_error
from mlkit.losses import MSE
from mlkit.neural_network.initializers import GlorotUniform, HeNormal, RandomNormal, Zeros
from mlkit.neural_network.layers import Dense
from mlkit.parameter import Parameter

GRADIENT_TOLERANCE = 1e-7
SIZES = [(1, 1), (1, 4), (4, 1), (3, 5), (8, 2)]
BATCHES = [1, 2, 7]


def rng(seed=0):
    return np.random.default_rng(seed)


def dense(input_dim=3, output_dim=2, seed=0, **kwargs):
    """A Dense layer with random (non-zero) weights and bias."""
    kwargs.setdefault("bias_initializer", RandomNormal(0.0, 0.5))
    return Dense(input_dim, output_dim, random_generator=rng(seed), **kwargs)


def hand_layer():
    layer = Dense(2, 3, random_generator=rng(),
                  weight_initializer=lambda shape, g: np.array([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]]),
                  bias_initializer=lambda shape, g: np.array([[0.5, 0.0, -0.5]]))
    return layer


# =============================================================================
# 1. Construction
# =============================================================================
def test_default_initializers_are_glorot_uniform_weights_and_zero_bias():
    layer = Dense(4, 3, random_generator=rng(5))
    np.testing.assert_array_equal(layer.weights.value, GlorotUniform()((4, 3), rng(5)))
    np.testing.assert_array_equal(layer.bias.value, np.zeros(3))


def test_weights_are_drawn_before_the_bias_from_the_same_generator():
    generator = rng(6)
    expected_weights = HeNormal()((5, 2), generator)
    expected_bias = RandomNormal(0.0, 1.0)((1, 2), generator).ravel()
    layer = Dense(5, 2, random_generator=rng(6), weight_initializer=HeNormal(),
                  bias_initializer=RandomNormal(0.0, 1.0))
    np.testing.assert_array_equal(layer.weights.value, expected_weights)
    np.testing.assert_array_equal(layer.bias.value, expected_bias)


def test_bias_initializer_is_called_with_a_2d_shape_and_flattened():
    shapes = []

    def recording_initializer(shape, generator):
        shapes.append(shape)
        return np.arange(shape[1], dtype=float).reshape(shape)

    layer = Dense(3, 4, random_generator=rng(), bias_initializer=recording_initializer)
    assert shapes == [(1, 4)]
    assert layer.bias.shape == (4,)
    np.testing.assert_array_equal(layer.bias.value, [0.0, 1.0, 2.0, 3.0])


def test_parameters_are_named_with_the_right_shapes_and_no_gradient():
    layer = Dense(3, 5, random_generator=rng())
    assert (layer.weights.name, layer.weights.shape) == ("weights", (3, 5))
    assert (layer.bias.name, layer.bias.shape) == ("bias", (5,))
    assert layer.weights.grad is None and layer.bias.grad is None
    assert isinstance(layer.weights, Parameter) and isinstance(layer.bias, Parameter)


def test_parameters_property_returns_the_same_objects_every_time():
    layer = dense()
    assert layer.parameters == (layer.weights, layer.bias)
    assert layer.parameters[0] is layer.parameters[0] and isinstance(layer.parameters, tuple)


def test_same_seed_gives_the_same_layer_and_different_seeds_differ():
    np.testing.assert_array_equal(dense(seed=1).weights.value, dense(seed=1).weights.value)
    assert not np.array_equal(dense(seed=1).weights.value, dense(seed=2).weights.value)


def test_global_random_state_is_not_touched():
    np.random.seed(7)
    _, keys, position, *_ = np.random.get_state()
    dense()
    _, keys_after, position_after, *_ = np.random.get_state()
    np.testing.assert_array_equal(keys_after, keys)
    assert position_after == position


def test_sizes_are_stored_as_python_ints():
    layer = Dense(np.int64(3), np.uint8(2), random_generator=rng())
    assert (layer.input_dim, layer.output_dim) == (3, 2) and type(layer.input_dim) is int


@pytest.mark.parametrize("input_dim, output_dim, error, message", [
    (0, 2, ValueError, "input_dim must be positive"), (3, -1, ValueError, "output_dim must be positive"),
    (3.0, 2, TypeError, "input_dim must be an integer"), (3, 2.5, TypeError, "output_dim must be an integer"),
    (True, 2, TypeError, "input_dim"), (3, "2", TypeError, "output_dim"), (None, 2, TypeError, "input_dim"),
])
def test_invalid_sizes_are_rejected(input_dim, output_dim, error, message):
    with pytest.raises(error, match=message):
        Dense(input_dim, output_dim, random_generator=rng())


@pytest.mark.parametrize("bad", [None, 0, np.random.RandomState(0), "rng", np.random.PCG64(0)],
                         ids=["None", "int", "RandomState", "str", "bit_generator"])
def test_random_generator_must_be_a_generator(bad):
    with pytest.raises(TypeError, match="random_generator must be a np.random.Generator"):
        Dense(3, 2, random_generator=bad)


@pytest.mark.parametrize("bad", [None, 0, np.random.RandomState(0)], ids=["None", "int", "RandomState"])
def test_random_generator_is_checked_even_if_the_initializers_ignore_it(bad):
    with pytest.raises(TypeError, match="random_generator must be a np.random.Generator"):
        Dense(3, 2, random_generator=bad, weight_initializer=lambda shape, g: np.ones(shape),
              bias_initializer=lambda shape, g: np.zeros(shape))


def test_random_generator_is_required_and_keyword_only():
    with pytest.raises(TypeError):
        Dense(3, 2)
    with pytest.raises(TypeError):
        Dense(3, 2, rng())


@pytest.mark.parametrize("which", ["weight_initializer", "bias_initializer"])
def test_initializer_must_be_callable(which):
    with pytest.raises(TypeError, match=f"{which} must be callable"):
        Dense(3, 2, random_generator=rng(), **{which: "glorot_uniform"})


@pytest.mark.parametrize("which, bad_shape", [
    ("weight_initializer", (2, 3)), ("weight_initializer", (3,)), ("weight_initializer", (1, 3, 2)),
    ("bias_initializer", (2,)), ("bias_initializer", (2, 1)), ("bias_initializer", (1, 3)),
])
def test_initializer_returning_the_wrong_shape_is_rejected(which, bad_shape):
    with pytest.raises(ValueError, match=f"{which} returned shape"):
        Dense(3, 2, random_generator=rng(), **{which: lambda shape, g: np.zeros(bad_shape)})


@pytest.mark.parametrize("which", ["weight_initializer", "bias_initializer"])
def test_initializer_returning_non_real_data_is_rejected(which):
    with pytest.raises(TypeError, match=f"expected real numbers for {which}"):
        Dense(3, 2, random_generator=rng(), **{which: lambda shape, g: np.full(shape, "x")})


def test_initializer_errors_propagate():
    with pytest.raises(ValueError, match="shape must be"):
        Dense(3, 2, random_generator=rng(), weight_initializer=lambda shape, g: Zeros()((0, 1), g))


def test_initial_values_are_owned_copies():
    source = np.ones((3, 2))
    layer = Dense(3, 2, random_generator=rng(), weight_initializer=lambda shape, g: source)
    source[0, 0] = 99.0
    assert layer.weights.value[0, 0] == 1.0


def test_repr():
    assert repr(Dense(4, 7, random_generator=rng())) == "Dense(input_dim=4, output_dim=7)"


# =============================================================================
# 2. Hand-computed values and closed forms
# =============================================================================
def test_forward_hand_example():
    """[1, 2] @ [[1, 0, -1], [2, 1, 0]] + [0.5, 0, -0.5] = [5.5, 2, -1.5]."""
    np.testing.assert_array_equal(hand_layer().forward([[1.0, 2.0]]), [[5.5, 2.0, -1.5]])


def test_backward_hand_example():
    layer = hand_layer()
    layer.forward([[1.0, 2.0]])
    input_gradient = layer.backward([[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(layer.weights.grad, [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])   # X^T G
    np.testing.assert_array_equal(layer.bias.grad, [1.0, 2.0, 3.0])                       # sum of rows
    np.testing.assert_array_equal(input_gradient, [[-2.0, 4.0]])                          # G W^T


def test_backward_two_sample_hand_example():
    layer = hand_layer()
    layer.forward([[1.0, 2.0], [0.0, -1.0]])
    layer.backward([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    np.testing.assert_array_equal(layer.weights.grad, [[1.0, 0.0, 0.0], [2.0, -1.0, -1.0]])
    np.testing.assert_array_equal(layer.bias.grad, [1.0, 1.0, 1.0])


@pytest.mark.parametrize("input_dim, output_dim", SIZES)
@pytest.mark.parametrize("batch", BATCHES)
def test_forward_and_backward_match_the_matrix_formulas(input_dim, output_dim, batch):
    layer = dense(input_dim, output_dim, seed=batch)
    generator = rng(100 + batch)
    X, G = generator.normal(size=(batch, input_dim)), generator.normal(size=(batch, output_dim))
    W, b = layer.weights.value, layer.bias.value
    np.testing.assert_allclose(layer.forward(X), X @ W + b, rtol=1e-14)
    np.testing.assert_allclose(layer.backward(G), G @ W.T, rtol=1e-14)
    np.testing.assert_allclose(layer.weights.grad, X.T @ G, rtol=1e-14)
    np.testing.assert_allclose(layer.bias.grad, G.sum(axis=0), rtol=1e-14)


def test_loops_reference():
    """Element-wise definitions: Z_nj = sum_i X_ni W_ij + b_j, dW_ij = sum_n X_ni G_nj, ..."""
    layer = dense(3, 4, seed=3)
    generator = rng(4)
    X, G = generator.normal(size=(5, 3)), generator.normal(size=(5, 4))
    W, b = layer.weights.value, layer.bias.value
    Z, dX = layer.forward(X), layer.backward(G)
    for n in range(5):
        for j in range(4):
            assert Z[n, j] == pytest.approx(sum(X[n, i] * W[i, j] for i in range(3)) + b[j], rel=1e-13, abs=1e-15)
    for i in range(3):
        for j in range(4):
            assert layer.weights.grad[i, j] == pytest.approx(sum(X[n, i] * G[n, j] for n in range(5)), rel=1e-13, abs=1e-15)
        for n in range(5):
            assert dX[n, i] == pytest.approx(sum(G[n, j] * W[i, j] for j in range(4)), rel=1e-13, abs=1e-15)


def test_linear_regression_gradient_matches_the_closed_form():
    """L = MSE(XW + b, Y): dL/dW = (2/M) X^T (XW + b - Y), dL/db = (2/M) sum_rows(XW + b - Y)."""
    layer = dense(4, 2, seed=8)
    generator = rng(9)
    X, Y = generator.normal(size=(10, 4)), generator.normal(size=(10, 2))
    prediction = layer.forward(X)
    layer.backward(MSE().gradient(Y, prediction))
    residual = X @ layer.weights.value + layer.bias.value - Y
    np.testing.assert_allclose(layer.weights.grad, 2 / 20 * X.T @ residual, rtol=1e-13)
    np.testing.assert_allclose(layer.bias.grad, 2 / 20 * residual.sum(axis=0), rtol=1e-13)


# =============================================================================
# 3. Gradients against finite differences
# =============================================================================
def surrogate_setup(input_dim, output_dim, batch, seed):
    """Layer, input and fixed random upstream gradient for L = sum(Z * G)."""
    layer = dense(input_dim, output_dim, seed=seed)
    generator = rng(1000 + seed)
    X = generator.normal(size=(batch, input_dim))
    G = generator.normal(size=(batch, output_dim))
    return layer, X, G


@pytest.mark.parametrize("input_dim, output_dim", SIZES)
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("seed", [0, 1])
def test_input_gradient_matches_finite_differences(input_dim, output_dim, batch, seed):
    layer, X, G = surrogate_setup(input_dim, output_dim, batch, seed)
    layer.forward(X)
    analytic = layer.backward(G)
    numerical = numerical_gradient(lambda x: np.sum(layer.forward(x) * G), X)
    assert relative_error(analytic, numerical) < GRADIENT_TOLERANCE


@pytest.mark.parametrize("input_dim, output_dim", SIZES)
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("which", ["weights", "bias"])
def test_parameter_gradients_match_finite_differences(input_dim, output_dim, batch, seed, which):
    layer, X, G = surrogate_setup(input_dim, output_dim, batch, seed)
    layer.forward(X)
    layer.backward(G)
    error = check_parameter_gradient(lambda: np.sum(layer.forward(X) * G), getattr(layer, which))
    assert error < GRADIENT_TOLERANCE


@pytest.mark.parametrize("which", ["weights", "bias"])
def test_parameter_gradients_with_a_real_loss_match_finite_differences(which):
    layer = dense(5, 3, seed=11)
    generator = rng(12)
    X, Y = generator.normal(size=(9, 5)), generator.normal(size=(9, 3))
    layer.backward(MSE().gradient(Y, layer.forward(X)))
    assert check_parameter_gradient(lambda: MSE().value(Y, layer.forward(X)), getattr(layer, which)) < GRADIENT_TOLERANCE


# =============================================================================
# 4. Properties of the gradients
# =============================================================================
def test_duplicating_the_batch_doubles_the_parameter_gradients():
    """Batch sums, not means: the 1/n belongs to the loss."""
    layer, X, G = surrogate_setup(3, 2, 4, 0)
    layer.forward(X)
    input_gradient = layer.backward(G)
    weights_grad, bias_grad = layer.weights.grad, layer.bias.grad
    layer.forward(np.vstack([X, X]))
    doubled_input_gradient = layer.backward(np.vstack([G, G]))
    np.testing.assert_allclose(layer.weights.grad, 2 * weights_grad, rtol=1e-14)
    np.testing.assert_allclose(layer.bias.grad, 2 * bias_grad, rtol=1e-14)
    np.testing.assert_allclose(doubled_input_gradient, np.vstack([input_gradient, input_gradient]), rtol=1e-14)


def test_gradients_are_overwritten_not_accumulated():
    layer, X, G = surrogate_setup(3, 2, 4, 1)
    layer.forward(X)
    layer.backward(5.0 * G)
    layer.backward(G)
    np.testing.assert_allclose(layer.weights.grad, X.T @ G, rtol=1e-14)
    np.testing.assert_allclose(layer.bias.grad, G.sum(axis=0), rtol=1e-14)


def test_backward_is_linear_in_the_upstream_gradient():
    layer, X, G = surrogate_setup(4, 3, 5, 2)
    H = rng(3).normal(size=G.shape)
    layer.forward(X)
    combined = layer.backward(2.0 * G - 3.0 * H)
    weights_combined = layer.weights.grad
    separate = 2.0 * layer.backward(G) - 3.0 * layer.backward(H)
    np.testing.assert_allclose(combined, separate, rtol=1e-12, atol=1e-14)
    layer.backward(G)
    weights_g = layer.weights.grad
    layer.backward(H)
    np.testing.assert_allclose(weights_combined, 2.0 * weights_g - 3.0 * layer.weights.grad, rtol=1e-12, atol=1e-14)


def test_forward_is_affine():
    layer = dense(3, 4, seed=4)
    generator = rng(5)
    A, B = generator.normal(size=(6, 3)), generator.normal(size=(6, 3))
    b = layer.bias.value
    np.testing.assert_allclose(layer.forward(A + B), layer.forward(A) + layer.forward(B) - b, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(layer.forward(np.zeros((2, 3))), np.tile(b, (2, 1)), rtol=0, atol=0)


def test_samples_are_independent_in_forward_and_backward():
    layer, X, G = surrogate_setup(3, 2, 5, 6)
    full_output = layer.forward(X)
    full_input_gradient = layer.backward(G)
    for n in range(5):
        np.testing.assert_allclose(layer.forward(X[n:n + 1]), full_output[n:n + 1], rtol=1e-14)
        np.testing.assert_allclose(layer.backward(G[n:n + 1]), full_input_gradient[n:n + 1], rtol=1e-14)


def test_weight_gradient_is_the_sum_of_per_sample_outer_products():
    layer, X, G = surrogate_setup(3, 2, 5, 7)
    layer.forward(X)
    layer.backward(G)
    np.testing.assert_allclose(layer.weights.grad, sum(np.outer(X[n], G[n]) for n in range(5)), rtol=1e-13)


def test_zero_upstream_gradient_gives_zero_gradients():
    layer, X, _ = surrogate_setup(3, 2, 4, 8)
    layer.forward(X)
    np.testing.assert_array_equal(layer.backward(np.zeros((4, 2))), np.zeros((4, 3)))
    np.testing.assert_array_equal(layer.weights.grad, np.zeros((3, 2)))
    np.testing.assert_array_equal(layer.bias.grad, np.zeros(2))


# =============================================================================
# 5. The layer contract
# =============================================================================
@pytest.mark.parametrize("batch", [0, 1, 6])
def test_output_shapes_and_dtypes(batch):
    layer = dense(3, 2)
    output = layer.forward(np.ones((batch, 3)))
    input_gradient = layer.backward(np.ones((batch, 2)))
    assert output.shape == (batch, 2) and input_gradient.shape == (batch, 3)
    assert output.dtype == input_gradient.dtype == np.float64
    assert layer.weights.grad.shape == (3, 2) and layer.bias.grad.shape == (2,)


def test_empty_batch_gives_zero_parameter_gradients():
    layer = dense(3, 2)
    layer.forward(np.empty((0, 3)))
    layer.backward(np.empty((0, 2)))
    np.testing.assert_array_equal(layer.weights.grad, np.zeros((3, 2)))
    np.testing.assert_array_equal(layer.bias.grad, np.zeros(2))


@pytest.mark.parametrize("bad_shape", [(3,), (), (4, 2), (4, 4), (1, 4, 3), (3, 4)], ids=str)
def test_forward_rejects_inputs_that_are_not_n_by_input_dim(bad_shape):
    with pytest.raises(ValueError, match="Dense expects input of shape \\(n_samples, 3\\)"):
        dense(3, 2).forward(np.ones(bad_shape))


@pytest.mark.parametrize("bad", [[["a", "b", "c"]], [[None, 1, 2]], np.ones((2, 3)) * 1j], ids=["str", "none", "complex"])
def test_forward_rejects_non_real_input(bad):
    with pytest.raises(TypeError, match="expected real numbers for X"):
        dense(3, 2).forward(bad)


def test_backward_before_forward_raises():
    with pytest.raises(RuntimeError, match="backward\\(\\) called before forward\\(\\)"):
        dense().backward(np.ones((1, 2)))


def test_backward_after_a_failed_first_forward_still_raises():
    layer = dense(3, 2)
    with pytest.raises(ValueError):
        layer.forward(np.ones((2, 4)))
    with pytest.raises(RuntimeError):
        layer.backward(np.ones((2, 2)))


@pytest.mark.parametrize("bad_shape", [(2,), (1, 2), (4, 1), (2, 4), (4, 3), (4, 2, 1), (5, 2), ()], ids=str)
def test_backward_rejects_wrongly_shaped_gradients_even_if_broadcastable(bad_shape):
    layer = dense(3, 2)
    layer.forward(np.ones((4, 3)))
    with pytest.raises(ValueError, match="does not match the output shape \\(4, 2\\)"):
        layer.backward(np.ones(bad_shape))
    assert layer.weights.grad is None and layer.bias.grad is None


def test_backward_rejects_non_real_gradients():
    layer = dense(3, 2)
    layer.forward(np.ones((1, 3)))
    with pytest.raises(TypeError, match="expected real numbers for upstream_grad"):
        layer.backward([["a", "b"]])


def test_failed_forward_keeps_the_previous_cache():
    layer, X, G = surrogate_setup(3, 2, 4, 9)
    layer.forward(X)
    with pytest.raises(ValueError):
        layer.forward(np.ones((7, 5)))
    layer.backward(G)
    np.testing.assert_allclose(layer.weights.grad, X.T @ G, rtol=1e-14)


def test_backward_uses_the_most_recent_forward():
    layer, X, G = surrogate_setup(3, 2, 4, 10)
    layer.forward(rng(1).normal(size=(9, 3)))
    layer.forward(X)
    layer.backward(G)
    np.testing.assert_allclose(layer.weights.grad, X.T @ G, rtol=1e-14)


def test_backward_uses_the_weights_of_the_forward_pass():
    """If the weights are reassigned between forward and backward, dL/dX still uses the old W."""
    layer, X, G = surrogate_setup(3, 2, 4, 11)
    old_weights = layer.weights.value
    layer.forward(X)
    layer.weights.value = np.zeros((3, 2))
    np.testing.assert_allclose(layer.backward(G), G @ old_weights.T, rtol=1e-14)


def test_forward_uses_the_current_parameter_values():
    layer = dense(3, 2)
    layer.weights.value = np.ones((3, 2))
    layer.bias.value = [1.0, -1.0]
    np.testing.assert_array_equal(layer.forward([[1.0, 2.0, 3.0]]), [[7.0, 5.0]])


def test_backward_can_be_repeated_with_the_same_result():
    layer, X, G = surrogate_setup(3, 2, 4, 12)
    layer.forward(X)
    first = layer.backward(G)
    np.testing.assert_array_equal(layer.backward(G), first)


def test_arguments_are_never_modified_and_read_only_arguments_work():
    layer, X, G = surrogate_setup(3, 2, 4, 13)
    X.flags.writeable = False
    G.flags.writeable = False
    originals = X.copy(), G.copy()
    layer.forward(X)
    layer.backward(G)
    np.testing.assert_array_equal(X, originals[0])
    np.testing.assert_array_equal(G, originals[1])


def test_outputs_never_share_memory_with_inputs_or_parameters():
    layer, X, G = surrogate_setup(3, 2, 4, 14)
    output = layer.forward(X)
    input_gradient = layer.backward(G)
    for array in (X, G, layer.weights.value, layer.bias.value, layer.weights.grad, layer.bias.grad):
        assert not np.shares_memory(output, array) and not np.shares_memory(input_gradient, array)


def test_lists_integers_and_booleans_are_accepted():
    layer = hand_layer()
    np.testing.assert_array_equal(layer.forward([[1, 2]]), [[5.5, 2.0, -1.5]])
    np.testing.assert_array_equal(layer.forward(np.array([[True, False]])), [[1.5, 0.0, -1.5]])
    np.testing.assert_array_equal(layer.backward([[1, 2, 3]]), [[-2.0, 4.0]])


def test_non_contiguous_and_fortran_ordered_inputs_give_the_same_result():
    layer, X, G = surrogate_setup(3, 2, 6, 15)
    reference_output = layer.forward(X)
    reference_input_gradient = layer.backward(G)
    reference_weights_grad = layer.weights.grad
    wide = np.zeros((6, 6))
    wide[:, ::2] = X
    for variant in (wide[:, ::2], np.asfortranarray(X)):
        np.testing.assert_allclose(layer.forward(variant), reference_output, rtol=1e-14)
        np.testing.assert_allclose(layer.backward(np.asfortranarray(G)), reference_input_gradient, rtol=1e-14)
        np.testing.assert_allclose(layer.weights.grad, reference_weights_grad, rtol=1e-14)


def test_training_flag_changes_nothing():
    layer, X, _ = surrogate_setup(3, 2, 4, 16)
    np.testing.assert_array_equal(layer.forward(X, training=True), layer.forward(X, training=False))


def test_nan_input_propagates_to_its_row_only():
    layer = dense(3, 2)
    X = np.ones((3, 3))
    X[1, 0] = np.nan
    output = layer.forward(X)
    assert np.all(np.isnan(output[1])) and not np.any(np.isnan(output[[0, 2]]))


def test_instances_do_not_share_parameters_or_caches():
    first, second = dense(3, 2, seed=1), dense(3, 2, seed=1)
    assert first.weights is not second.weights
    first.forward(np.ones((2, 3)))
    with pytest.raises(RuntimeError):
        second.backward(np.ones((2, 2)))
    first.weights.value = np.zeros((3, 2))
    assert not np.array_equal(second.weights.value, np.zeros((3, 2)))
