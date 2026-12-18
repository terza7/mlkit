"""Tests of src/mlkit/neural_network/network.py (Network).

Sections:
    1. Construction: accepted and rejected layer sequences.
    2. Parameters: collection, order, identity.
    3. Forward and backward: equal to applying the layers by hand.
    4. Call order, the training flag and failed passes.
    5. Nesting, gradients against finite differences, a short training run.
"""

import numpy as np
import pytest

from gradcheck import check_network_gradients
from mlkit.losses import MSE, CategoricalCrossentropy
from mlkit.neural_network.activations import (
    ELU, GELU, SELU, Activation, LeakyReLU, Linear, ReLU, Sigmoid, Softmax, Softplus, Swish, Tanh,
)
from mlkit.neural_network.initializers import RandomNormal
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network

ALL_ACTIVATIONS = [Linear, ReLU, LeakyReLU, ELU, SELU, Sigmoid, Tanh, Softplus, Swish, GELU, Softmax]


def rng(seed=0):
    return np.random.default_rng(seed)


def dense(generator, input_dim, output_dim):
    return Dense(input_dim, output_dim, random_generator=generator, bias_initializer=RandomNormal(0.0, 0.3))


def mlp(seed=0):
    g = rng(seed)
    return Network([dense(g, 4, 6), Tanh(), dense(g, 6, 5), ReLU(), dense(g, 5, 3), Softmax()])


class _RecordingLayer:
    """Follows the protocol, records the calls and their arguments, adds `shift`."""

    def __init__(self, log, name, shift=0.0):
        self.log, self.name, self.shift = log, name, shift
        self.parameters = ()

    def forward(self, input_array, training=False):
        self.log.append(("forward", self.name, training))
        return np.asarray(input_array, dtype=float) + self.shift

    def backward(self, upstream_grad):
        self.log.append(("backward", self.name))
        return 2.0 * np.asarray(upstream_grad, dtype=float)


class _FailingLayer(_RecordingLayer):
    def forward(self, input_array, training=False):
        raise ValueError("deliberate failure")


# =============================================================================
# 1. Construction
# =============================================================================
def test_layers_are_stored_as_a_tuple_in_order():
    g = rng()
    layers = [dense(g, 3, 4), ReLU(), dense(g, 4, 1)]
    network = Network(layers)
    assert isinstance(network.layers, tuple)
    assert all(a is b for a, b in zip(network.layers, layers)) and len(network.layers) == 3


def test_later_changes_to_the_list_do_not_affect_the_network():
    layers = [ReLU(), Tanh()]
    network = Network(layers)
    layers.append(Sigmoid())
    layers[0] = Softplus()
    assert len(network.layers) == 2 and isinstance(network.layers[0], ReLU)


def test_a_tuple_and_a_single_layer_network_are_accepted():
    assert len(Network((ReLU(),)).layers) == 1
    np.testing.assert_array_equal(Network([Linear()]).forward([[1.0, -2.0]]), [[1.0, -2.0]])


def test_layers_attribute_cannot_be_modified_in_place():
    network = Network([ReLU()])
    with pytest.raises((TypeError, AttributeError)):
        network.layers.append(Tanh())


def test_empty_network_is_rejected():
    for empty in ([], ()):
        with pytest.raises(ValueError, match="at least one layer"):
            Network(empty)


@pytest.mark.parametrize("bad", [ReLU(), None, "relu", 3, {ReLU()}, (layer for layer in [ReLU()]),
                                 {"a": ReLU()}, np.array([1, 2])],
                         ids=["single_layer", "None", "str", "int", "set", "generator", "dict", "ndarray"])
def test_layers_must_be_a_list_or_tuple(bad):
    with pytest.raises(TypeError, match="layers must be a list or tuple of layers"):
        Network(bad)


class _NoBackward:
    parameters = ()

    def forward(self, input_array, training=False):
        return input_array


class _NoParameters:
    def forward(self, input_array, training=False):
        return input_array

    def backward(self, upstream_grad):
        return upstream_grad


class _NonCallableForward:
    parameters = ()
    forward = "not a method"

    def backward(self, upstream_grad):
        return upstream_grad


@pytest.mark.parametrize("bad, message", [
    (_NoBackward(), "layer 1 \\(_NoBackward\\) has no backward\\(\\) method"),
    (_NoParameters(), "layer 1 \\(_NoParameters\\) has no 'parameters' attribute"),
    (_NonCallableForward(), "layer 1 \\(_NonCallableForward\\) has no forward\\(\\) method"),
    (np.tanh, "layer 1 \\(ufunc\\) has no forward\\(\\) method"),
    (Tanh, "layer 1 is the class Tanh, not an instance"),
    (None, "layer 1 \\(NoneType\\) has no forward"),
], ids=["no_backward", "no_parameters", "forward_not_callable", "ufunc", "class_not_instance", "None"])
def test_elements_must_follow_the_layer_protocol(bad, message):
    with pytest.raises(TypeError, match=message):
        Network([ReLU(), bad])


def test_the_same_layer_object_twice_is_rejected():
    relu = ReLU()
    with pytest.raises(ValueError, match="the same layer object appears more than once"):
        Network([relu, Tanh(), relu])
    layer = dense(rng(), 3, 3)
    with pytest.raises(ValueError, match="more than once"):
        Network([layer, layer])


def test_shared_parameters_are_rejected():
    first = dense(rng(), 3, 3)
    second = dense(rng(), 3, 3)
    second.weights = first.weights
    with pytest.raises(ValueError, match="two layers share a Parameter"):
        Network([first, second])


def test_equal_but_distinct_layers_are_fine():
    network = Network([ReLU(), ReLU(), dense(rng(1), 2, 2), dense(rng(1), 2, 2)])
    assert len(network.parameters) == 4


def test_repr_lists_the_layers():
    g = rng()
    text = repr(Network([dense(g, 3, 4), ReLU(), dense(g, 4, 1)]))
    assert text.startswith("Network([") and text.endswith("])")
    assert "Dense(input_dim=3, output_dim=4)" in text and "Dense(input_dim=4, output_dim=1)" in text
    assert text.index("input_dim=3") < text.index("ReLU") < text.index("input_dim=4")


# =============================================================================
# 2. Parameters
# =============================================================================
@pytest.mark.parametrize("activation_class", ALL_ACTIVATIONS)
def test_every_activation_has_an_empty_parameter_tuple(activation_class):
    activation = activation_class()
    assert activation.parameters == () and isinstance(activation.parameters, tuple)


def test_activation_base_class_declares_no_parameters():
    assert Activation.parameters == ()


def test_parameters_are_collected_in_layer_order():
    network = mlp()
    expected = [p for layer in network.layers for p in layer.parameters]
    assert len(network.parameters) == 6 and isinstance(network.parameters, tuple)
    assert all(a is b for a, b in zip(network.parameters, expected))
    assert [p.name for p in network.parameters] == ["weights", "bias"] * 3
    assert network.parameters[0] is network.layers[0].weights and network.parameters[5] is network.layers[4].bias


def test_parameters_are_the_live_objects():
    network = mlp()
    network.parameters[0].value = np.zeros((4, 6))
    np.testing.assert_array_equal(network.layers[0].weights.value, np.zeros((4, 6)))


def test_network_without_trainable_layers_has_no_parameters():
    assert Network([ReLU(), Tanh()]).parameters == ()


# =============================================================================
# 3. Forward and backward equal the layers applied by hand
# =============================================================================
def by_hand(layers, X, G):
    output = X
    for layer in layers:
        output = layer.forward(output)
    gradient = G
    for layer in reversed(layers):
        gradient = layer.backward(gradient)
    return output, gradient, [p.grad for layer in layers for p in layer.parameters]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_and_backward_equal_the_layers_applied_by_hand(seed):
    generator = rng(100 + seed)
    X, G = generator.normal(size=(7, 4)), generator.normal(size=(7, 3))
    expected_output, expected_gradient, expected_grads = by_hand(mlp(seed).layers, X, G)
    network = mlp(seed)
    np.testing.assert_array_equal(network.forward(X), expected_output)
    np.testing.assert_array_equal(network.backward(G), expected_gradient)
    for parameter, grad in zip(network.parameters, expected_grads):
        np.testing.assert_array_equal(parameter.grad, grad)


def test_layers_are_called_forward_in_order_and_backward_in_reverse():
    log = []
    network = Network([_RecordingLayer(log, "a"), _RecordingLayer(log, "b"), _RecordingLayer(log, "c")])
    network.forward([[1.0]], training=True)
    network.backward([[1.0]])
    assert log == [("forward", "a", True), ("forward", "b", True), ("forward", "c", True),
                   ("backward", "c"), ("backward", "b"), ("backward", "a")]


def test_each_layer_receives_the_previous_output():
    log = []
    network = Network([_RecordingLayer(log, "a", 1.0), _RecordingLayer(log, "b", 10.0)])
    np.testing.assert_array_equal(network.forward([[0.0]]), [[11.0]])
    np.testing.assert_array_equal(network.backward([[3.0]]), [[12.0]])   # x2 per layer


def test_hand_example_through_dense_relu_dense():
    first = Dense(2, 2, random_generator=rng(), weight_initializer=lambda s, g: np.array([[1.0, -1.0], [2.0, 0.0]]))
    second = Dense(2, 1, random_generator=rng(), weight_initializer=lambda s, g: np.array([[1.0], [3.0]]),
                   bias_initializer=lambda s, g: np.array([[0.5]]))
    network = Network([first, ReLU(), second])
    # z1 = [1*1 + 1*2, -1*1 + 0] = [3, -1]; relu = [3, 0]; out = 3*1 + 0*3 + 0.5 = 3.5
    np.testing.assert_array_equal(network.forward([[1.0, 1.0]]), [[3.5]])
    input_gradient = network.backward([[2.0]])
    np.testing.assert_array_equal(second.weights.grad, [[6.0], [0.0]])
    np.testing.assert_array_equal(second.bias.grad, [2.0])
    np.testing.assert_array_equal(first.weights.grad, [[2.0, 0.0], [2.0, 0.0]])   # g1 = [2, 0] after ReLU
    np.testing.assert_array_equal(first.bias.grad, [2.0, 0.0])
    np.testing.assert_array_equal(input_gradient, [[2.0, 4.0]])


def test_output_and_gradient_shapes():
    network = mlp()
    output = network.forward(np.ones((5, 4)))
    assert output.shape == (5, 3) and output.dtype == np.float64
    assert network.backward(np.ones((5, 3))).shape == (5, 4)


def test_arguments_are_not_modified():
    network = mlp()
    X, G = rng(3).normal(size=(4, 4)), rng(4).normal(size=(4, 3))
    X.flags.writeable = False
    G.flags.writeable = False
    copies = X.copy(), G.copy()
    network.forward(X)
    network.backward(G)
    np.testing.assert_array_equal(X, copies[0])
    np.testing.assert_array_equal(G, copies[1])


def test_lists_are_accepted():
    network = mlp()
    np.testing.assert_array_equal(network.forward([[1, 2, 3, 4]]), network.forward(np.array([[1.0, 2.0, 3.0, 4.0]])))


# =============================================================================
# 4. Call order, training flag, failures
# =============================================================================
def test_backward_before_forward_raises():
    with pytest.raises(RuntimeError, match="backward\\(\\) called before a successful forward\\(\\)"):
        mlp().backward(np.ones((1, 3)))


def test_backward_after_a_failed_forward_raises_even_if_an_earlier_one_succeeded():
    """The first layers already cached the new input; mixing caches would give wrong gradients."""
    network = mlp()
    network.forward(np.ones((2, 4)))
    with pytest.raises(ValueError):
        network.forward(np.ones((2, 5)))          # fails in the first Dense
    with pytest.raises(RuntimeError, match="successful forward"):
        network.backward(np.ones((2, 3)))


def test_failure_in_a_middle_layer_also_blocks_backward():
    log = []
    network = Network([_RecordingLayer(log, "a"), _FailingLayer(log, "b"), _RecordingLayer(log, "c")])
    with pytest.raises(ValueError, match="deliberate failure"):
        network.forward([[1.0]])
    assert log == [("forward", "a", False)]
    with pytest.raises(RuntimeError):
        network.backward([[1.0]])


def test_a_successful_forward_after_a_failure_allows_backward_again():
    network = mlp()
    with pytest.raises(ValueError):
        network.forward(np.ones((2, 5)))
    network.forward(np.ones((2, 4)))
    assert network.backward(np.ones((2, 3))).shape == (2, 4)


def test_layer_errors_propagate_unchanged():
    network = mlp()
    with pytest.raises(ValueError, match="Dense expects input of shape \\(n_samples, 4\\)"):
        network.forward(np.ones(4))
    with pytest.raises(TypeError, match="expected real numbers"):
        network.forward([["a", "b", "c", "d"]])
    network.forward(np.ones((2, 4)))
    with pytest.raises(ValueError, match="does not match"):
        network.backward(np.ones((2, 4)))


@pytest.mark.parametrize("flag", [True, False, np.True_, np.False_])
def test_training_flag_is_passed_to_every_layer(flag):
    log = []
    network = Network([_RecordingLayer(log, "a"), _RecordingLayer(log, "b")])
    network.forward([[0.0]], training=flag)
    assert [entry[2] for entry in log] == [bool(flag)] * 2


def test_training_defaults_to_false():
    log = []
    Network([_RecordingLayer(log, "a")]).forward([[0.0]])
    assert log == [("forward", "a", False)]


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0, np.array(True)], ids=str)
def test_training_must_be_a_bool(bad):
    with pytest.raises(TypeError, match="training must be a bool"):
        mlp().forward(np.ones((1, 4)), training=bad)


def test_training_type_error_does_not_break_a_previous_forward():
    """The flag is checked before any layer runs, so all caches still belong to the last forward."""
    network = mlp()
    X, G = rng(14).normal(size=(2, 4)), rng(15).normal(size=(2, 3))
    network.forward(X)
    expected = network.backward(G)
    with pytest.raises(TypeError):
        network.forward(np.ones((5, 4)), training="yes")
    np.testing.assert_array_equal(network.backward(G), expected)


def test_backward_uses_the_most_recent_forward():
    network = mlp()
    X = rng(5).normal(size=(3, 4))
    G = rng(6).normal(size=(3, 3))
    network.forward(rng(7).normal(size=(9, 4)))
    network.forward(X)
    first = network.backward(G)
    reference = mlp()
    reference.forward(X)
    np.testing.assert_array_equal(first, reference.backward(G))


# =============================================================================
# 5. Nesting, finite differences, training
# =============================================================================
def test_networks_can_be_nested():
    g = rng(8)
    inner = Network([dense(g, 4, 5), Tanh()])
    outer = Network([inner, dense(g, 5, 2), Sigmoid()])
    assert outer.parameters == inner.parameters + outer.layers[1].parameters
    X, G = rng(9).normal(size=(3, 4)), rng(10).normal(size=(3, 2))
    flat = Network([inner.layers[0], inner.layers[1], outer.layers[1], outer.layers[2]])
    expected_output, expected_gradient = flat.forward(X), flat.backward(G)
    np.testing.assert_array_equal(outer.forward(X), expected_output)
    np.testing.assert_array_equal(outer.backward(G), expected_gradient)


def test_nested_network_sharing_a_parameter_is_rejected():
    g = rng(11)
    layer = dense(g, 3, 3)
    with pytest.raises(ValueError, match="share a Parameter"):
        Network([Network([layer]), Network([layer])])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_network_gradients_match_finite_differences(seed):
    network = mlp(seed)
    generator = rng(200 + seed)
    X, Y = generator.normal(size=(6, 4)), generator.dirichlet(np.ones(3), size=6)
    errors = check_network_gradients(network.layers, CategoricalCrossentropy(), X, Y)
    assert max(errors.values()) < 1e-7
    # The same check through the Network object itself as one "layer".
    errors = check_network_gradients([network], CategoricalCrossentropy(), X, Y)
    assert set(errors) == {"input"} | {f"0.{p.name}" for p in network.parameters}
    assert max(errors.values()) < 1e-7


def test_gradient_descent_fits_a_small_regression_problem():
    """End to end: plain gradient descent on y = sin(x) with a 1-16-1 tanh network."""
    g = rng(12)
    network = Network([Dense(1, 16, random_generator=g), Tanh(), Dense(16, 1, random_generator=g)])
    X = np.linspace(-3, 3, 64).reshape(-1, 1)
    Y = np.sin(X)
    loss = MSE()
    initial = loss.value(Y, network.forward(X))
    for _ in range(2000):
        network.backward(loss.gradient(Y, network.forward(X, training=True)))
        for parameter in network.parameters:
            parameter.value = parameter.value - 0.1 * parameter.grad
    final = loss.value(Y, network.forward(X))
    assert final < 0.01 < initial and final < initial / 20


def test_softmax_classifier_learns_three_separable_blobs():
    g = rng(13)
    centers = np.array([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])
    labels = np.repeat(np.arange(3), 30)
    X = centers[labels] + 0.5 * g.normal(size=(90, 2))
    Y = np.eye(3)[labels]
    network = Network([Dense(2, 8, random_generator=g), ReLU(), Dense(8, 3, random_generator=g), Softmax()])
    loss = CategoricalCrossentropy()
    for _ in range(300):
        network.backward(loss.gradient(Y, network.forward(X, training=True)))
        for parameter in network.parameters:
            parameter.value = parameter.value - 0.5 * parameter.grad
    accuracy = np.mean(network.forward(X).argmax(axis=1) == labels)
    assert accuracy == 1.0
