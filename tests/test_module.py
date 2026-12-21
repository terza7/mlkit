"""Tests of src/mlkit/neural_network/module.py (Module, add, concat, no_grad).

Sections:
    1. no_grad: same outputs, nothing kept, backward refused, state restored.
    2. Calling layers: layer(X) equals layer.forward(X).
    3. Module against Network: the same layers give the same bits.
    4. Free-form graphs: skip connections, branches, shared layers, nesting,
       checked by hand and against finite differences.
    5. Parameters: found in attributes and containers, each once.
    6. Mistakes raise: NumPy on a Value, wrong shapes, foreign values,
       layers that would not be trained, backward without forward.
    7. Training a Module with fit, predict and an optimizer.
"""

import threading

import numpy as np
import pytest

from gradcheck import check_network_gradients
from mlkit.losses import MSE, CategoricalCrossentropy, SparseCategoricalCrossentropy
from mlkit.metrics import accuracy
from mlkit.neural_network.activations import (
    ELU, GELU, SELU, LeakyReLU, Linear, ReLU, Sigmoid, Softmax, Softplus, Swish, Tanh)
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.module import Module, Value, add, concat, grad_enabled, no_grad
from mlkit.neural_network.network import Network
from mlkit.neural_network.training import fit, predict
from mlkit.optimizers import SGD, Adam

ACTIVATIONS = [Linear, Sigmoid, Tanh, ReLU, LeakyReLU, ELU, SELU, Softplus, Softmax, Swish, GELU]


def rng(seed=0):
    return np.random.default_rng(seed)


def dense(n_in, n_out, g):
    return Dense(n_in, n_out, random_generator=g)


def module(function, **layers):
    """A Module with the given layers whose forward is ``function(self, x)``."""
    class Custom(Module):
        def __init__(self):
            for name, layer in layers.items():
                setattr(self, name, layer)

        def forward(self, x):
            return function(self, x)

    return Custom()


def gradient_errors(network, n_in=3, n_out=2, seed=5):
    g = rng(seed)
    return check_network_gradients([network], MSE(), g.normal(size=(4, n_in)), g.normal(size=(4, n_out)))


# =============================================================================
# 1. no_grad
# =============================================================================
@pytest.mark.parametrize("make", [lambda: dense(3, 2, rng())] + ACTIVATIONS
                         + [lambda: Network([dense(3, 2, rng()), Tanh()]),
                            lambda: module(lambda self, x: self.a(x), a=dense(3, 2, rng()))])
def test_no_grad_gives_the_same_output_and_blocks_backward(make):
    layer, X = make(), rng(1).normal(size=(4, 3))
    expected = layer.forward(X)                        # leaves a cache behind
    with no_grad():
        output = layer.forward(X)
    np.testing.assert_array_equal(output, expected)
    with pytest.raises(RuntimeError, match="outside no_grad"):
        layer.backward(np.ones_like(output))           # must not use the older cache
    layer.forward(X)
    assert layer.backward(np.ones_like(output)).shape == X.shape


@pytest.mark.parametrize("activation_class", ACTIVATIONS)
def test_no_grad_keeps_no_arrays_in_an_activation(activation_class):
    activation = activation_class()
    with no_grad():
        activation.forward(rng().normal(size=(4, 3)))
    assert not any(isinstance(value, np.ndarray) for value in vars(activation).values())


def test_no_grad_keeps_no_arrays_in_dense_and_no_tape_in_a_module():
    layer = dense(3, 2, rng())
    network = module(lambda self, x: self.a(x), a=layer)
    network.forward(np.ones((4, 3)))
    assert layer._input is not None and network._tape.entries
    with no_grad():
        network.forward(np.ones((4, 3)))
    assert layer._input is None and layer._forward_weights is None and network._tape is None


def test_no_grad_is_restored_after_nesting_and_errors():
    assert grad_enabled()
    with no_grad():
        with no_grad():
            assert not grad_enabled()
        assert not grad_enabled()
    assert grad_enabled()
    with pytest.raises(KeyError):
        with no_grad():
            raise KeyError
    assert grad_enabled()


def test_no_grad_does_not_affect_other_threads():
    seen = []
    with no_grad():
        thread = threading.Thread(target=lambda: seen.append(grad_enabled()))
        thread.start()
        thread.join()
    assert seen == [True]


def test_gradients_are_possible_with_training_false():
    network = Network([dense(3, 2, rng()), Tanh()])
    network.forward(np.ones((4, 3)), training=False)
    assert network.backward(np.ones((4, 2))).shape == (4, 3)


# =============================================================================
# 2. Calling layers
# =============================================================================
class ModeSpy:
    """Follows the layer protocol without the base class; records `training`."""
    parameters = ()

    def __init__(self):
        self.modes = []

    def forward(self, X, training=False):
        self.modes.append(training)
        return X * 1.0

    def backward(self, G):
        return G


def test_calling_a_layer_with_an_array_is_forward():
    X = rng().normal(size=(4, 3))
    for layer in [dense(3, 2, rng()), Softmax(), Network([dense(3, 2, rng()), ReLU()])]:
        np.testing.assert_array_equal(layer(X), layer.forward(X))
    spy = ModeSpy()
    network = Network([spy])
    network(X)
    network(X, training=True)
    assert spy.modes == [False, True]


@pytest.mark.parametrize("training", [False, True, np.True_])
def test_the_mode_reaches_every_layer_also_in_nested_networks(training):
    spies = [ModeSpy() for _ in range(3)]
    inner = module(lambda self, x: self.net(x), net=Network([spies[1]]))
    outer = module(lambda self, x: self.inner(self.wrap(x)), wrap=Network([spies[0], spies[2]]), inner=inner)
    outer(np.ones((2, 3)), training=training)
    assert [spy.modes for spy in spies] == [[bool(training)]] * 3


# =============================================================================
# 3. Module against Network
# =============================================================================
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_sequential_module_equals_a_network_bit_for_bit(seed):
    def layers():
        g = rng(seed)
        return [dense(3, 5, g), Tanh(), dense(5, 2, g), Softmax()]

    def sequential(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    network, free = Network(layers()), module(sequential, layers=layers())
    X, G = rng(9).normal(size=(6, 3)), rng(10).normal(size=(6, 2))
    np.testing.assert_array_equal(network.forward(X, training=True), free(X, training=True))
    np.testing.assert_array_equal(network.backward(G), free.backward(G))
    assert len(free.parameters) == 4
    for a, b in zip(network.parameters, free.parameters, strict=True):
        np.testing.assert_array_equal(a.grad, b.grad)


# =============================================================================
# 4. Free-form graphs
# =============================================================================
def test_hand_example_skip_connection():
    """y = x W + x with W = [[2]]: y = 3x, dL/dx = 3g, dL/dW = x g."""
    layer = dense(1, 1, rng())
    layer.weights.value = [[2.0]]
    network = module(lambda self, x: self.a(x) + x, a=layer)
    np.testing.assert_array_equal(network(np.array([[5.0]])), [[15.0]])
    np.testing.assert_array_equal(network.backward([[7.0]]), [[21.0]])
    np.testing.assert_array_equal(layer.weights.grad, [[35.0]])
    np.testing.assert_array_equal(layer.bias.grad, [7.0])


def test_hand_example_the_same_layer_twice():
    """y = w(w x) = w^2 x: dy/dw = 2 w x = 12, dy/dx = w^2 = 4 for w = 2, x = 3."""
    layer = dense(1, 1, rng())
    layer.weights.value = [[2.0]]
    network = module(lambda self, x: self.a(self.a(x)), a=layer)
    np.testing.assert_array_equal(network([[3.0]]), [[12.0]])
    np.testing.assert_array_equal(network.backward([[1.0]]), [[4.0]])
    np.testing.assert_array_equal(layer.weights.grad, [[12.0]])
    np.testing.assert_array_equal(layer.bias.grad, [3.0])          # y = w(wx + b) + b: dy/db = w + 1


def test_adding_a_value_to_itself_doubles_the_gradient():
    network = module(lambda self, x: x + x)
    np.testing.assert_array_equal(network([[1.0, -2.0]]), [[2.0, -4.0]])
    np.testing.assert_array_equal(network.backward([[3.0, 5.0]]), [[6.0, 10.0]])


def test_concat_joins_columns_and_cuts_the_gradient():
    network = module(lambda self, x: concat([x, self.a(x), x]), a=LeakyReLU(0.5))
    np.testing.assert_array_equal(network([[2.0, -4.0]]), [[2, -4, 2, -2, 2, -4]])
    gradient = network.backward([[1.0, 10.0, 2.0, 20.0, 4.0, 40.0]])
    np.testing.assert_array_equal(gradient, [[1 + 2 + 4, 10 + 0.5 * 20 + 40]])


def three_uses(self, x):
    h = self.b(self.a(x))
    return self.c(concat([h, self.b(h) + h]))


GRAPHS = {
    "residual": lambda g: module(lambda self, x: self.c(self.act(self.a(x)) + x),
                                 a=dense(3, 3, g), act=Tanh(), c=dense(3, 2, g)),
    "branches": lambda g: module(lambda self, x: self.c(concat([self.s(self.a(x)), self.t(self.b(x)), x])),
                                 a=dense(3, 4, g), s=Sigmoid(), b=dense(3, 2, g), t=Tanh(), c=dense(9, 2, g)),
    "shared_dense": lambda g: module(lambda self, x: self.c(self.act(self.a(self.act(self.a(x))))),
                                     a=dense(3, 3, g), act=Tanh(), c=dense(3, 2, g)),
    "shared_softmax_and_fan_out": lambda g: module(three_uses, a=dense(3, 4, g), b=Softmax(), c=dense(8, 2, g)),
    "shared_network": lambda g: module(lambda self, x: self.c(self.net(self.net(x)) + x),
                                       net=Network([dense(3, 3, g), Tanh()]), c=dense(3, 2, g)),
    "shared_module": lambda g: module(
        lambda self, x: self.c(self.block(self.block(x))),
        block=module(lambda self, x: self.act(self.a(x)) + x, a=dense(3, 3, g), act=Swish()), c=dense(3, 2, g)),
    "module_in_network": lambda g: Network([
        dense(3, 4, g), module(lambda self, x: self.act(self.a(x)) + x, a=dense(4, 4, g), act=GELU()),
        dense(4, 2, g)]),
}


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("graph", GRAPHS)
def test_gradients_match_finite_differences(graph, seed):
    network = GRAPHS[graph](rng(seed))
    errors = gradient_errors(network)
    assert len(errors) >= 1 and max(errors.values()) < 1e-6


def test_control_flow_may_differ_in_every_call():
    network = module(lambda self, x: self.c(self.a(x)) if self.deep else self.c(x), a=dense(2, 2, rng()),
                     c=dense(2, 1, rng(1)))
    network.deep = True
    X, G = rng(2).normal(size=(3, 2)), np.ones((3, 1))
    network(X)
    network.backward(G)
    assert np.any(network.a.weights.grad != 0)
    network.deep = False
    network(X)
    np.testing.assert_array_equal(network.backward(G), G @ network.c.weights.value.T)
    np.testing.assert_array_equal(network.a.weights.grad, np.zeros((2, 2)))   # unused now: 0, not the old one


def test_an_unused_result_does_not_change_the_gradient():
    def forward(self, x):
        self.a(x)
        return self.c(x)

    network = module(forward, a=dense(2, 2, rng()), c=dense(2, 1, rng(1)))
    network(np.ones((3, 2)))
    network.backward(np.ones((3, 1)))
    assert np.all(network.a.weights.grad == 0) and np.any(network.c.weights.grad != 0)


def test_backward_twice_gives_the_same_gradients():
    network = GRAPHS["shared_module"](rng())
    network(rng(1).normal(size=(4, 3)))
    first = network.backward(np.ones((4, 2)))
    gradients = [p.grad for p in network.parameters]
    np.testing.assert_array_equal(network.backward(np.ones((4, 2))), first)
    for a, b in zip(gradients, network.parameters, strict=True):
        np.testing.assert_array_equal(a, b.grad)


def test_inherited_forward_can_be_extended_with_super():
    class Base(Module):
        def __init__(self):
            self.a = dense(3, 2, rng())

        def forward(self, x):
            return self.a(x)

    class Child(Base):
        def forward(self, x):
            h = super().forward(x)
            return h + h

    X = rng(1).normal(size=(4, 3))
    np.testing.assert_array_equal(Child()(X), 2 * Base()(X))
    assert max(gradient_errors(Child()).values()) < 1e-6


def test_arguments_and_the_returned_array_are_independent():
    X, G = rng().normal(size=(2, 3)), np.ones((2, 3))
    X.flags.writeable = G.flags.writeable = False
    network = module(lambda self, x: x)
    output = network(X)
    np.testing.assert_array_equal(output, X)
    assert not np.shares_memory(output, X)
    np.testing.assert_array_equal(network.backward(G), G)
    residual = module(lambda self, x: self.a(x) + x + x, a=dense(3, 3, rng()))
    residual(X)
    residual.backward(G)                               # sums must not write into G
    np.testing.assert_array_equal(G, np.ones((2, 3)))


# =============================================================================
# 5. Parameters
# =============================================================================
def test_parameters_are_found_in_attributes_and_containers_in_order_and_once():
    g = rng()
    a, b, c, d, e = (dense(2, 2, g) for _ in range(5))
    network = module(lambda self, x: x, first=a, many=[b, (ReLU(), c)], table={"d": d}, again=a,
                     inner=module(lambda self, x: x, e=e), number=3, text="no layer", layer_class=Dense)
    expected = [p for layer in (a, b, c, d, e) for p in layer.parameters]
    assert [id(p) for p in network.parameters] == [id(p) for p in expected]


def test_repr_lists_the_layers():
    network = module(lambda self, x: x, a=dense(2, 3, rng()), act=ReLU(), n=5)
    text = repr(network)
    assert text.startswith("Custom(\n    a=Dense(input_dim=2, output_dim=3),\n    act=") and "n=5" not in text
    assert repr(module(lambda self, x: x)) == "Custom()"


# =============================================================================
# 6. Mistakes raise
# =============================================================================
@pytest.mark.parametrize("function, error, message", [
    (lambda self, x: np.exp(x), TypeError, "ufunc"),
    (lambda self, x: x * 2, TypeError, "unsupported operand"),
    (lambda self, x: np.ones((2, 3)) + x, TypeError, "add expects Values .*got ndarray"),
    (lambda self, x: np.concatenate([x, x]), TypeError, "a Value is not an array"),
    (lambda self, x: self.a.forward(x), TypeError, "call layers as layer"),
    (lambda self, x: self.a(x.data), TypeError, "must return a Value, got ndarray"),
    (lambda self, x: None, TypeError, "must return a Value, got NoneType"),
    (lambda self, x: x + 1.0, TypeError, "add expects Values .*got float"),
    (lambda self, x: x + self.a(x), ValueError, r"equal shapes, got \(2, 3\) and \(2, 2\)"),
    (lambda self, x: concat(x), TypeError, "list or tuple"),
    (lambda self, x: concat([]), ValueError, "at least one"),
    (lambda self, x: concat([x, x.data]), TypeError, "concat expects Values"),
    (lambda self, x: self.a(x, training=True), TypeError, "do not pass training"),
    (lambda self, x: Dense(3, 2, random_generator=rng())(x), ValueError, "not stored in an attribute"),
], ids=["ufunc", "times", "array_plus", "np_concat", "layer_forward", "data", "none", "plus_float", "shapes",
        "concat_value", "concat_empty", "concat_array", "training", "unknown_layer"])
def test_mistakes_in_forward_raise(function, error, message):
    network = module(function, a=dense(3, 2, rng()))
    with pytest.raises(error, match=message):
        network(np.ones((2, 3)))
    with pytest.raises(RuntimeError, match="before a successful forward"):
        network.backward(np.ones((2, 2)))


def test_values_of_another_forward_pass_are_rejected():
    kept = []

    def forward(self, x):
        kept.append(x)
        return kept[0] if self.leak else x + kept[0]

    network = module(forward)
    network.leak = False
    network([[1.0]])
    with pytest.raises(ValueError, match="different forward passes"):
        network([[1.0]])
    network.leak = True
    with pytest.raises(ValueError, match="another forward pass"):
        network([[1.0]])


def test_concat_needs_two_dimensional_values_with_equal_rows():
    network = module(lambda self, x: concat([x, x]))
    with pytest.raises(ValueError, match=r"concat needs 2-D values .*\(3,\)"):
        network([1.0, 2.0, 3.0])

    class Halve(ModeSpy):
        def forward(self, X, training=False):
            return X[::2]

    with pytest.raises(ValueError, match="same number of rows"):
        module(lambda self, x: concat([x, Network([Halve()])(x)]))(np.ones((4, 2)))


def test_backward_needs_a_forward_and_the_right_shape():
    network = module(lambda self, x: self.a(x), a=dense(3, 2, rng()))
    with pytest.raises(RuntimeError, match="before a successful forward"):
        network.backward(np.ones((2, 2)))
    network(np.ones((2, 3)))
    with pytest.raises(ValueError, match=r"\(2,\) does not match the output shape \(2, 2\)"):
        network.backward(np.ones(2))
    with pytest.raises(TypeError, match="real numbers"):
        network.backward([["a", "b"]])
    with pytest.raises(ValueError):                    # a failed forward also blocks backward
        network(np.ones((2, 4)))
    with pytest.raises(RuntimeError):
        network.backward(np.ones((2, 2)))


def test_the_gradient_shape_is_checked_also_without_layers():
    """add alone would accept any shape and return a wrong gradient."""
    network = module(lambda self, x: x + x)
    network(np.ones((2, 3)))
    with pytest.raises(ValueError, match="does not match the output shape"):
        network.backward(np.ones(3))


def test_network_refuses_backward_after_no_grad_also_for_layers_that_ignore_it():
    network = Network([ModeSpy()])
    with no_grad():
        network.forward(np.ones((2, 3)))
    with pytest.raises(RuntimeError, match="outside no_grad"):
        network.backward(np.ones((2, 3)))


def test_input_and_mode_are_checked():
    network = module(lambda self, x: x)
    with pytest.raises(TypeError, match="training must be a bool"):
        network([[1.0]], training=1)
    with pytest.raises(TypeError, match="expected real numbers for X"):
        network([["a"]])


def test_a_module_must_implement_forward():
    class Empty(Module):
        pass

    with pytest.raises(NotImplementedError, match=r"Empty must implement forward\(self, x\)"):
        Empty()(np.ones((2, 2)))


def test_value_shows_its_shape_and_data():
    seen = []
    module(lambda self, x: (seen.append(x), x)[1])([[1.0, 2.0]])
    value = seen[0]
    assert isinstance(value, Value) and value.shape == (1, 2) and repr(value) == "Value(shape=(1, 2))"
    np.testing.assert_array_equal(value.data, [[1.0, 2.0]])


def test_add_and_concat_outside_a_module_raise():
    with pytest.raises(TypeError, match="add expects Values"):
        add(np.ones(2), np.ones(2))
    with pytest.raises(TypeError, match="concat expects Values"):
        concat([np.ones((1, 2))])


# =============================================================================
# 7. Training
# =============================================================================
def test_fit_trains_a_residual_classifier():
    g = rng(3)
    labels = g.integers(0, 3, size=240)
    X = np.array([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])[labels] + g.normal(size=(240, 2))
    network = module(lambda self, x: self.s(self.out(self.act(self.a(x)) + self.skip(x))),
                     a=dense(2, 8, g), act=ReLU(), skip=dense(2, 8, g), out=dense(8, 3, g), s=Softmax())
    history = fit(network, SparseCategoricalCrossentropy(), Adam(network.parameters, 0.01), X, labels, epochs=15,
                  batch_size=16, random_generator=rng(), validation_data=(X, labels), metrics={"accuracy": accuracy})
    assert history["val_accuracy"][-1] > 0.95 and history["loss"][-1] < history["loss"][0]
    np.testing.assert_allclose(predict(network, X, 7), network(X), rtol=1e-13)


def test_a_layer_unused_in_a_pass_does_not_break_the_optimizer():
    network = module(lambda self, x: self.c(x), unused=dense(3, 3, rng()), c=dense(3, 2, rng()))
    before = network.unused.weights.value
    optimizer = SGD(network.parameters, 0.1)
    output = network(np.ones((2, 3)), training=True)
    network.backward(CategoricalCrossentropy().gradient(np.eye(2), Softmax()(output)))
    optimizer.step()
    np.testing.assert_array_equal(network.unused.weights.value, before)
