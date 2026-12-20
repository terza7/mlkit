"""Tests of src/mlkit/optimizers.py (Optimizer, SGD).

Sections:
    1. Construction: accepted and rejected parameter collections.
    2. The learning rate: validation at construction and on every assignment.
    3. step(): the update rule, gradients used once, atomicity, no in-place changes.
    4. Convergence theory: the quadratic, eta < 2 / lambda_max, linear regression.
    5. End to end: XOR and a classifier trained with the optimizer.
    6. The subclass contract.
"""

import numpy as np
import pytest

from mlkit.losses import MSE, BinaryCrossentropy, CategoricalCrossentropy
from mlkit.neural_network.activations import ReLU, Sigmoid, Softmax, Tanh
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network
from mlkit.optimizers import SGD, Optimizer
from mlkit.parameter import Parameter


def rng(seed=0):
    return np.random.default_rng(seed)


def parameter_with_grad(value, grad, name="w"):
    parameter = Parameter(value, name)
    parameter.grad = grad
    return parameter


def train_step(network, loss, optimizer, X, Y):
    network.backward(loss.gradient(Y, network.forward(X, training=True)))
    optimizer.step()


# =============================================================================
# 1. Construction
# =============================================================================
def test_parameters_are_stored_as_a_tuple_in_order():
    first, second = Parameter([1.0], "a"), Parameter([2.0], "b")
    optimizer = SGD([first, second])
    assert isinstance(optimizer.parameters, tuple)
    assert optimizer.parameters[0] is first and optimizer.parameters[1] is second


def test_network_parameters_are_accepted_directly():
    g = rng()
    network = Network([Dense(3, 4, random_generator=g), ReLU(), Dense(4, 2, random_generator=g)])
    optimizer = SGD(network.parameters, learning_rate=0.1)
    assert optimizer.parameters == network.parameters


def test_a_generator_is_read_once_and_kept():
    parameters = [Parameter([1.0], "a"), Parameter([2.0], "b")]
    optimizer = SGD(p for p in parameters)
    assert len(optimizer.parameters) == 2
    for parameter in parameters:
        parameter.grad = [1.0]
    optimizer.step()                       # a consumed generator would update nothing
    assert [p.value[0] for p in parameters] == [0.99, 1.99]


def test_later_changes_to_the_list_do_not_affect_the_optimizer():
    parameters = [Parameter([1.0], "a")]
    optimizer = SGD(parameters)
    parameters.append(Parameter([2.0], "b"))
    assert len(optimizer.parameters) == 1


def test_a_single_parameter_is_rejected_with_a_hint():
    with pytest.raises(TypeError, match="got a single Parameter; pass a tuple such as \\(layer.weights,\\)"):
        SGD(Parameter([1.0], "w"))


@pytest.mark.parametrize("bad, type_name", [(5, "int"), (None, "NoneType"), (1.5, "float")])
def test_non_iterables_are_rejected(bad, type_name):
    with pytest.raises(TypeError, match=f"parameters must be an iterable of Parameter, got {type_name}"):
        SGD(bad)


@pytest.mark.parametrize("bad_element, type_name", [
    (np.ones(3), "ndarray"), ([1.0], "list"), ("w", "str"), (None, "NoneType"), (Dense, "type"),
])
def test_elements_must_be_parameters(bad_element, type_name):
    with pytest.raises(TypeError, match=f"parameter 1 is {type_name}, expected Parameter"):
        SGD([Parameter([1.0], "a"), bad_element])


def test_a_string_is_rejected_element_by_element():
    with pytest.raises(TypeError, match="parameter 0 is str"):
        SGD("weights")


def test_a_layer_instead_of_its_parameters_is_rejected():
    layer = Dense(2, 2, random_generator=rng())
    with pytest.raises(TypeError):
        SGD(layer)
    with pytest.raises(TypeError, match="parameter 0 is Dense"):
        SGD([layer])


@pytest.mark.parametrize("empty", [[], (), iter([]), set()], ids=["list", "tuple", "iterator", "set"])
def test_empty_collections_are_rejected(empty):
    with pytest.raises(ValueError, match="an optimizer needs at least one parameter"):
        SGD(empty)


def test_the_same_parameter_twice_is_rejected():
    parameter = Parameter([1.0], "w")
    with pytest.raises(ValueError, match="must not contain the same Parameter twice"):
        SGD([parameter, Parameter([2.0], "b"), parameter])


def test_equal_but_distinct_parameters_are_fine():
    assert len(SGD([Parameter([1.0], "w"), Parameter([1.0], "w")]).parameters) == 2


def test_parameters_are_checked_before_the_learning_rate():
    with pytest.raises(ValueError, match="at least one parameter"):
        SGD([], learning_rate=-1.0)


def test_repr():
    assert repr(SGD([Parameter([1.0], "a"), Parameter([2.0], "b")], learning_rate=0.5)) == \
        "SGD(learning_rate=0.5, n_parameters=2)"


# =============================================================================
# 2. The learning rate
# =============================================================================
def test_default_learning_rate():
    assert SGD([Parameter([1.0], "w")]).learning_rate == 0.01


@pytest.mark.parametrize("value", [1e-12, 0.1, 1, np.float32(0.5), np.int64(2), 1e6])
def test_valid_learning_rates_are_stored_as_python_floats(value):
    optimizer = SGD([Parameter([1.0], "w")], learning_rate=value)
    assert optimizer.learning_rate == float(value) and type(optimizer.learning_rate) is float


@pytest.mark.parametrize("bad, error, message", [
    (0, ValueError, "learning_rate must be positive"),
    (-0.1, ValueError, "learning_rate must be positive"),
    (-0.0, ValueError, "learning_rate must be positive"),
    (float("nan"), ValueError, "learning_rate must be finite"),
    (float("inf"), ValueError, "learning_rate must be finite"),
    (True, TypeError, "learning_rate must be a real number"),
    ("0.1", TypeError, "learning_rate must be a real number"),
    (None, TypeError, "learning_rate must be a real number"),
    (1 + 0j, TypeError, "learning_rate must be a real number"),
], ids=["zero", "negative", "negative_zero", "nan", "inf", "bool", "str", "None", "complex"])
def test_invalid_learning_rates_are_rejected_at_construction_and_on_assignment(bad, error, message):
    with pytest.raises(error, match=message):
        SGD([Parameter([1.0], "w")], learning_rate=bad)
    optimizer = SGD([Parameter([1.0], "w")], learning_rate=0.3)
    with pytest.raises(error, match=message):
        optimizer.learning_rate = bad
    assert optimizer.learning_rate == 0.3


def test_learning_rate_can_be_changed_between_steps():
    parameter = parameter_with_grad([1.0], [1.0])
    optimizer = SGD([parameter], learning_rate=0.5)
    optimizer.step()
    optimizer.learning_rate = 0.25
    parameter.grad = [1.0]
    optimizer.step()
    assert parameter.value[0] == 0.25


# =============================================================================
# 3. step()
# =============================================================================
def test_hand_example():
    weights = parameter_with_grad([[1.0, 2.0]], [[0.5, -1.0]], "weights")
    bias = parameter_with_grad([3.0], [2.0], "bias")
    SGD([weights, bias], learning_rate=0.1).step()
    np.testing.assert_allclose(weights.value, [[0.95, 2.1]], rtol=1e-15)
    np.testing.assert_allclose(bias.value, [2.8], rtol=1e-15)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_update_equals_value_minus_learning_rate_times_gradient(seed):
    g = rng(seed)
    parameters = [parameter_with_grad(g.normal(size=shape), g.normal(size=shape), f"p{i}")
                  for i, shape in enumerate([(3, 4), (4,), (1, 1), (5, 2)])]
    expected = [p.value - 0.37 * p.grad for p in parameters]
    SGD(parameters, learning_rate=0.37).step()
    for parameter, value in zip(parameters, expected):
        np.testing.assert_array_equal(parameter.value, value)


def test_gradients_are_cleared_after_a_step():
    parameters = [parameter_with_grad([1.0], [1.0], "a"), parameter_with_grad([2.0], [1.0], "b")]
    SGD(parameters).step()
    assert all(p.grad is None for p in parameters)


def test_step_before_backward_raises_and_names_the_parameter():
    with pytest.raises(RuntimeError, match="parameter 'w' has no gradient; call backward\\(\\) before every step\\(\\)"):
        SGD([Parameter([1.0], "w")]).step()


def test_a_second_step_without_backward_raises_instead_of_reusing_the_gradient():
    parameter = parameter_with_grad([1.0], [1.0])
    optimizer = SGD([parameter], learning_rate=0.5)
    optimizer.step()
    with pytest.raises(RuntimeError, match="has no gradient"):
        optimizer.step()
    assert parameter.value[0] == 0.5


def test_a_failed_step_changes_no_parameter():
    """All gradients are checked before the first update: all or nothing."""
    first = parameter_with_grad([1.0], [1.0], "first")
    second = parameter_with_grad([2.0], [1.0], "second")
    third = Parameter([3.0], "third")
    with pytest.raises(RuntimeError, match="'third'"):
        SGD([first, second, third]).step()
    assert (first.value[0], second.value[0], third.value[0]) == (1.0, 2.0, 3.0)
    assert first.grad is not None and second.grad is not None   # nothing cleared either


def test_step_assigns_new_arrays_and_never_modifies_old_ones():
    parameter = parameter_with_grad([1.0, 2.0], [1.0, 1.0])
    old_value, old_grad = parameter.value, parameter.grad
    SGD([parameter], learning_rate=0.5).step()
    np.testing.assert_array_equal(old_value, [1.0, 2.0])
    np.testing.assert_array_equal(old_grad, [1.0, 1.0])
    assert parameter.value is not old_value and not np.shares_memory(parameter.value, old_value)
    assert not parameter.value.flags.writeable


def test_shape_and_dtype_are_preserved():
    parameter = parameter_with_grad(np.ones((3, 2)), np.ones((3, 2)))
    SGD([parameter]).step()
    assert parameter.shape == (3, 2) and parameter.value.dtype == np.float64


def test_zero_gradient_leaves_the_value_unchanged():
    parameter = parameter_with_grad([1.5, -2.0], [0.0, 0.0])
    SGD([parameter], learning_rate=10.0).step()
    np.testing.assert_array_equal(parameter.value, [1.5, -2.0])


def test_nan_gradient_propagates_to_its_element_only():
    parameter = parameter_with_grad([1.0, 2.0], [np.nan, 1.0])
    SGD([parameter], learning_rate=0.5).step()
    assert np.isnan(parameter.value[0]) and parameter.value[1] == 1.5


def test_parameters_not_given_to_the_optimizer_are_untouched():
    trained = parameter_with_grad([1.0], [1.0], "trained")
    frozen = parameter_with_grad([5.0], [1.0], "frozen")
    SGD([trained], learning_rate=0.5).step()
    assert frozen.value[0] == 5.0 and frozen.grad is not None


def test_two_optimizers_on_disjoint_parameters_are_independent():
    a, b = parameter_with_grad([1.0], [1.0], "a"), parameter_with_grad([1.0], [1.0], "b")
    SGD([a], learning_rate=0.1).step()
    SGD([b], learning_rate=0.2).step()
    assert (a.value[0], b.value[0]) == (0.9, 0.8)


# =============================================================================
# 4. Convergence theory
# =============================================================================
def descend_quadratic(curvature, learning_rate, steps, start=1.0):
    """L = a theta^2 / 2, gradient a theta; returns the trajectory theta_0..theta_steps."""
    parameter = Parameter([start], "theta")
    optimizer = SGD([parameter], learning_rate=learning_rate)
    trajectory = [start]
    for _ in range(steps):
        parameter.grad = curvature * parameter.value
        optimizer.step()
        trajectory.append(parameter.value[0])
    return np.array(trajectory)


@pytest.mark.parametrize("curvature", [0.5, 2.0, 40.0])
@pytest.mark.parametrize("fraction", [0.1, 0.5, 1.0, 1.5, 1.9, 2.1])
def test_quadratic_trajectory_is_a_geometric_sequence(curvature, fraction):
    """theta_t = (1 - eta a)^t theta_0, for eta = fraction / a."""
    eta = fraction / curvature
    trajectory = descend_quadratic(curvature, eta, 20)
    np.testing.assert_allclose(trajectory, (1 - eta * curvature) ** np.arange(21), rtol=1e-12, atol=1e-300)


def test_quadratic_minimum_in_one_step_at_eta_one_over_a():
    assert descend_quadratic(4.0, 0.25, 1, start=7.0)[-1] == 0.0


def test_quadratic_converges_below_and_diverges_above_two_over_a():
    converging = descend_quadratic(2.0, 0.99, 200)          # eta a = 1.98, factor -0.98
    diverging = descend_quadratic(2.0, 1.01, 200)           # eta a = 2.02, factor -1.02
    assert abs(converging[-1]) < 1e-1 < 10 < abs(diverging[-1])
    assert np.all(np.diff(np.sign(diverging)) != 0)         # oscillates: sign flips every step


def linear_regression_problem(seed, n=40, d=3):
    g = rng(seed)
    X = g.normal(size=(n, d))
    Y = X @ g.normal(size=(d, 1)) + 0.5 + 0.1 * g.normal(size=(n, 1))
    X_bias = np.hstack([X, np.ones((n, 1))])
    hessian = 2.0 / n * X_bias.T @ X_bias                  # of the MSE in (W, b)
    solution = np.linalg.lstsq(X_bias, Y, rcond=None)[0]
    return X, Y, np.linalg.eigvalsh(hessian).max(), solution


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_linear_regression_converges_to_the_least_squares_solution(seed):
    X, Y, largest_eigenvalue, solution = linear_regression_problem(seed)
    layer = Dense(3, 1, random_generator=rng(seed))
    optimizer = SGD(layer.parameters, learning_rate=1.0 / largest_eigenvalue)
    for _ in range(3000):
        train_step(Network([layer]), MSE(), optimizer, X, Y)
    np.testing.assert_allclose(layer.weights.value, solution[:3], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(layer.bias.value, solution[3], rtol=1e-8)


@pytest.mark.parametrize("seed", [0, 1])
def test_linear_regression_step_size_limit_is_two_over_the_largest_eigenvalue(seed):
    """Gradient descent on a quadratic converges iff eta < 2 / lambda_max of the Hessian."""
    X, Y, largest_eigenvalue, _ = linear_regression_problem(seed)
    losses = {}
    for fraction in (1.9, 2.1):
        network = Network([Dense(3, 1, random_generator=rng(seed))])
        optimizer = SGD(network.parameters, learning_rate=fraction / largest_eigenvalue)
        for _ in range(400):
            train_step(network, MSE(), optimizer, X, Y)
        losses[fraction] = MSE().value(Y, network.forward(X))
    assert losses[1.9] < 0.05 and losses[2.1] > 1e3


def test_loss_decreases_monotonically_for_a_small_step():
    X, Y, largest_eigenvalue, _ = linear_regression_problem(3)
    network = Network([Dense(3, 1, random_generator=rng(3))])
    optimizer = SGD(network.parameters, learning_rate=0.5 / largest_eigenvalue)
    history = []
    for _ in range(50):
        history.append(MSE().value(Y, network.forward(X)))
        train_step(network, MSE(), optimizer, X, Y)
    assert np.all(np.diff(history) < 0)


# =============================================================================
# 5. End to end
# =============================================================================
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_xor_is_learned(seed):
    """XOR is not linearly separable: it needs the hidden layer."""
    g = rng(seed)
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = np.array([[0.0], [1.0], [1.0], [0.0]])
    network = Network([Dense(2, 8, random_generator=g), Tanh(), Dense(8, 1, random_generator=g), Sigmoid()])
    optimizer = SGD(network.parameters, learning_rate=0.5)
    for _ in range(3000):
        train_step(network, BinaryCrossentropy(), optimizer, X, Y)
    prediction = network.forward(X)
    np.testing.assert_array_equal(prediction > 0.5, Y > 0.5)
    assert BinaryCrossentropy().value(Y, prediction) < 0.05


def test_a_linear_model_cannot_learn_xor():
    g = rng(0)
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = np.array([[0.0], [1.0], [1.0], [0.0]])
    network = Network([Dense(2, 1, random_generator=g), Sigmoid()])
    optimizer = SGD(network.parameters, learning_rate=0.5)
    for _ in range(3000):
        train_step(network, BinaryCrossentropy(), optimizer, X, Y)
    assert BinaryCrossentropy().value(Y, network.forward(X)) > 0.6   # stays near ln 2


def test_mini_batch_training_of_a_classifier():
    g = rng(4)
    centers = np.array([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])
    labels = np.repeat(np.arange(3), 40)
    X = centers[labels] + 0.6 * g.normal(size=(120, 2))
    Y = np.eye(3)[labels]
    network = Network([Dense(2, 8, random_generator=g), ReLU(), Dense(8, 3, random_generator=g), Softmax()])
    optimizer = SGD(network.parameters, learning_rate=0.2)
    loss = CategoricalCrossentropy()
    initial = loss.value(Y, network.forward(X))
    for _ in range(30):
        order = g.permutation(120)
        for start in range(0, 120, 16):
            batch = order[start:start + 16]
            train_step(network, loss, optimizer, X[batch], Y[batch])
    assert loss.value(Y, network.forward(X)) < initial / 10
    assert np.mean(network.forward(X).argmax(axis=1) == labels) == 1.0


def test_training_with_the_optimizer_equals_the_manual_update():
    def build():
        g = rng(5)
        return Network([Dense(3, 4, random_generator=g), Tanh(), Dense(4, 2, random_generator=g)])

    X, Y = rng(6).normal(size=(5, 3)), rng(7).normal(size=(5, 2))
    with_optimizer, by_hand = build(), build()
    optimizer = SGD(with_optimizer.parameters, learning_rate=0.05)
    for _ in range(10):
        train_step(with_optimizer, MSE(), optimizer, X, Y)
        by_hand.backward(MSE().gradient(Y, by_hand.forward(X)))
        for parameter in by_hand.parameters:
            parameter.value = parameter.value - 0.05 * parameter.grad
    for a, b in zip(with_optimizer.parameters, by_hand.parameters):
        np.testing.assert_array_equal(a.value, b.value)


# =============================================================================
# 6. The subclass contract
# =============================================================================
def test_base_class_step_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="Optimizer must implement _update"):
        Optimizer([parameter_with_grad([1.0], [1.0])]).step()


def test_subclass_without_update_names_itself():
    class Incomplete(Optimizer):
        pass

    with pytest.raises(NotImplementedError, match="Incomplete must implement _update"):
        Incomplete([parameter_with_grad([1.0], [1.0])]).step()


def test_subclass_receives_every_parameter_once_with_its_gradient_in_order():
    seen = []

    class Recording(Optimizer):
        def _update(self, parameter):
            seen.append((parameter.name, float(parameter.grad[0])))

    parameters = [parameter_with_grad([0.0], [float(i)], f"p{i}") for i in range(4)]
    Recording(parameters).step()
    assert seen == [("p0", 0.0), ("p1", 1.0), ("p2", 2.0), ("p3", 3.0)]
    assert all(p.grad is None for p in parameters)


def test_an_update_that_raises_leaves_no_applied_gradient_behind():
    """Each gradient is cleared right after its update: a retry cannot apply it twice."""

    class FailsOnSecond(Optimizer):
        def _update(self, parameter):
            if parameter.name == "second":
                raise FloatingPointError("deliberate failure")
            parameter.value = parameter.value - parameter.grad

    first = parameter_with_grad([1.0], [1.0], "first")
    second = parameter_with_grad([1.0], [1.0], "second")
    optimizer = FailsOnSecond([first, second])
    with pytest.raises(FloatingPointError):
        optimizer.step()
    assert first.value[0] == 0.0 and first.grad is None
    assert second.value[0] == 1.0 and second.grad is not None
    with pytest.raises(RuntimeError, match="'first' has no gradient"):
        optimizer.step()
    assert first.value[0] == 0.0


def test_subclass_is_not_called_when_a_gradient_is_missing():
    calls = []

    class Recording(Optimizer):
        def _update(self, parameter):
            calls.append(parameter.name)

    with pytest.raises(RuntimeError):
        Recording([parameter_with_grad([0.0], [1.0], "a"), Parameter([0.0], "b")]).step()
    assert calls == []
