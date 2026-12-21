"""Tests of src/mlkit/optimizers.py (Optimizer, SGD, AdaGrad, RMSProp, Adam, AdamW).

Sections:
    1. Construction: accepted and rejected parameter collections.
    2. The learning rate: validation at construction and on every assignment.
    3. step(): the update rule, gradients used once, atomicity, no in-place changes.
    4. Convergence theory: the quadratic, eta < 2 / lambda_max, linear regression.
    5. End to end: XOR and a classifier trained with the optimizer.
    6. The subclass contract.
    7. Momentum: validation, the hand example, a reference implementation,
       state per parameter, schedules, stability limits and speed-up.
    8. Adaptive optimizers (AdaGrad, RMSProp, Adam, AdamW): construction,
       read-only and validated hyperparameters.
    9. Adaptive optimizers: the update rules, reference implementations,
       state, atomicity, scale invariance, convergence and end to end;
       AdaGrad's shrinking steps and AdamW's decoupled weight decay.
    10. Working in place: stored arrays stay untouched, scalars, memory.
"""

import tracemalloc

import numpy as np
import pytest

from mlkit.losses import MSE, BinaryCrossentropy, CategoricalCrossentropy
from mlkit.neural_network.activations import ReLU, Sigmoid, Softmax, Tanh
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network
from mlkit.optimizers import SGD, AdaGrad, Adam, AdamW, Optimizer, RMSProp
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


# =============================================================================
# 7. Momentum
# =============================================================================
def reference_momentum(values, gradients, learning_rate, momentum, nesterov):
    """Textbook momentum with zero-initialized velocities, written independently.

    `gradients[t][i]` is the gradient of parameter i at step t; returns the
    values after the last step.
    """
    values = [np.array(v, dtype=float) for v in values]
    velocities = [np.zeros_like(v) for v in values]
    for step_gradients in gradients:
        for i, g in enumerate(step_gradients):
            velocities[i] = momentum * velocities[i] + g
            direction = g + momentum * velocities[i] if nesterov else velocities[i]
            values[i] = values[i] - learning_rate * direction
    return values


def run_constant_gradient(nesterov, steps=3):
    parameter = Parameter([0.0], "w")
    optimizer = SGD([parameter], learning_rate=1.0, momentum=0.5, nesterov=nesterov)
    trajectory = []
    for _ in range(steps):
        parameter.grad = [1.0]
        optimizer.step()
        trajectory.append(parameter.value[0])
    return trajectory


def test_momentum_defaults():
    optimizer = SGD([Parameter([1.0], "w")])
    assert optimizer.momentum == 0.0 and type(optimizer.momentum) is float
    assert optimizer.nesterov is False


@pytest.mark.parametrize("value", [0, 0.0, 0.5, 0.9, 0.999, np.float32(0.5), np.int64(0)])
def test_valid_momenta_are_stored_as_python_floats(value):
    optimizer = SGD([Parameter([1.0], "w")], momentum=value)
    assert optimizer.momentum == float(value) and type(optimizer.momentum) is float


@pytest.mark.parametrize("bad, error, message", [
    (1, ValueError, r"momentum must be in \[0, 1\), got 1.0"),
    (1.5, ValueError, r"momentum must be in \[0, 1\)"),
    (-0.1, ValueError, r"momentum must be in \[0, 1\)"),
    (float("nan"), ValueError, "momentum must be finite"),
    (float("inf"), ValueError, "momentum must be finite"),
    (True, TypeError, "momentum must be a real number"),
    ("0.9", TypeError, "momentum must be a real number"),
    (None, TypeError, "momentum must be a real number"),
], ids=["one", "above_one", "negative", "nan", "inf", "bool", "str", "None"])
def test_invalid_momenta_are_rejected_at_construction_and_on_assignment(bad, error, message):
    with pytest.raises(error, match=message):
        SGD([Parameter([1.0], "w")], momentum=bad)
    optimizer = SGD([Parameter([1.0], "w")], momentum=0.3)
    with pytest.raises(error, match=message):
        optimizer.momentum = bad
    assert optimizer.momentum == 0.3


def test_momentum_just_below_one_is_accepted():
    assert SGD([Parameter([1.0], "w")], momentum=np.nextafter(1.0, 0.0)).momentum < 1.0


@pytest.mark.parametrize("bad", ["yes", 1, 0, 1.0, None, [True]], ids=["str", "int_1", "int_0", "float", "None", "list"])
def test_nesterov_must_be_a_bool(bad):
    with pytest.raises(TypeError, match=f"nesterov must be a bool, got {type(bad).__name__}"):
        SGD([Parameter([1.0], "w")], momentum=0.9, nesterov=bad)


def test_a_numpy_bool_is_accepted_and_stored_as_a_python_bool():
    optimizer = SGD([Parameter([1.0], "w")], momentum=0.9, nesterov=np.bool_(True))
    assert optimizer.nesterov is True


@pytest.mark.parametrize("zero", [0, 0.0, np.float64(0.0)])
def test_nesterov_without_momentum_is_rejected(zero):
    with pytest.raises(ValueError, match="nesterov momentum needs momentum > 0"):
        SGD([Parameter([1.0], "w")], momentum=zero, nesterov=True)


def test_nesterov_false_without_momentum_is_fine():
    assert SGD([Parameter([1.0], "w")], nesterov=False).nesterov is False


def test_the_nesterov_type_is_checked_before_its_combination_with_momentum():
    with pytest.raises(TypeError, match="nesterov must be a bool"):
        SGD([Parameter([1.0], "w")], momentum=0.0, nesterov=1)


def test_momentum_is_checked_before_nesterov():
    with pytest.raises(ValueError, match="momentum must be in"):
        SGD([Parameter([1.0], "w")], momentum=2.0, nesterov="yes")


def test_nesterov_is_read_only():
    optimizer = SGD([Parameter([1.0], "w")], momentum=0.9)
    with pytest.raises(AttributeError):
        optimizer.nesterov = True
    assert optimizer.nesterov is False


@pytest.mark.parametrize("kwargs, expected", [
    ({}, "SGD(learning_rate=0.01, n_parameters=1)"),
    ({"momentum": 0.9}, "SGD(learning_rate=0.01, momentum=0.9, n_parameters=1)"),
    ({"momentum": 0.9, "nesterov": True}, "SGD(learning_rate=0.01, momentum=0.9, nesterov=True, n_parameters=1)"),
])
def test_repr_with_momentum(kwargs, expected):
    assert repr(SGD([Parameter([1.0], "w")], **kwargs)) == expected


def test_hand_example_classical():
    """eta = 1, mu = 0.5, g = 1: v = 1, 1.5, 1.75 and theta = -1, -2.5, -4.25."""
    assert run_constant_gradient(nesterov=False) == [-1.0, -2.5, -4.25]


def test_hand_example_nesterov():
    """Steps g + mu v = 1.5, 1.75, 1.875, so theta = -1.5, -3.25, -5.125."""
    assert run_constant_gradient(nesterov=True) == [-1.5, -3.25, -5.125]


@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_a_reference_implementation(seed, nesterov):
    g = rng(seed)
    shapes = [(3, 2), (2,), (1, 4)]
    start = [g.normal(size=shape) for shape in shapes]
    gradients = [[g.normal(size=shape) for shape in shapes] for _ in range(12)]
    parameters = [Parameter(value, f"p{i}") for i, value in enumerate(start)]
    optimizer = SGD(parameters, learning_rate=0.07, momentum=0.8, nesterov=nesterov)
    for step_gradients in gradients:
        for parameter, grad in zip(parameters, step_gradients):
            parameter.grad = grad
        optimizer.step()
    expected = reference_momentum(start, gradients, 0.07, 0.8, nesterov)
    for parameter, value in zip(parameters, expected):
        np.testing.assert_allclose(parameter.value, value, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("seed", [0, 1])
def test_momentum_zero_is_exactly_plain_sgd_and_stores_no_velocities(seed):
    g = rng(seed)
    start, gradients = g.normal(size=(4, 3)), g.normal(size=(5, 4, 3))
    parameter = Parameter(start, "w")
    optimizer = SGD([parameter], learning_rate=0.1, momentum=0.0)
    expected = start
    for grad in gradients:
        parameter.grad = grad
        optimizer.step()
        expected = expected - 0.1 * grad
    np.testing.assert_array_equal(parameter.value, expected)
    assert optimizer._velocities == {}       # memory: no extra arrays without momentum


def test_each_parameter_has_its_own_velocity():
    a = Parameter([0.0], "a")
    b = Parameter([0.0], "b")
    optimizer = SGD([a, b], learning_rate=1.0, momentum=0.5)
    for grad_a, grad_b in [(1.0, -2.0), (1.0, 0.0), (1.0, 0.0)]:
        a.grad, b.grad = [grad_a], [grad_b]
        optimizer.step()
    assert a.value[0] == -4.25                      # as in the hand example
    assert b.value[0] == 2.0 + 1.0 + 0.5            # v = -2, -1, -0.5


def test_parameters_with_equal_values_do_not_share_a_velocity():
    a, b = Parameter([0.0], "a"), Parameter([0.0], "b")
    optimizer = SGD([a, b], learning_rate=1.0, momentum=0.5)
    a.grad, b.grad = [1.0], [0.0]
    optimizer.step()
    a.grad, b.grad = [0.0], [0.0]
    optimizer.step()
    assert a.value[0] == -1.5 and b.value[0] == 0.0


def test_two_optimizers_on_the_same_parameters_keep_separate_velocities():
    parameter = Parameter([0.0], "w")
    first = SGD([parameter], learning_rate=1.0, momentum=0.5)
    second = SGD([parameter], learning_rate=1.0, momentum=0.5)
    parameter.grad = [1.0]
    first.step()
    parameter.grad = [1.0]
    second.step()                    # its own first step: v = 1, not 1.5
    assert parameter.value[0] == -2.0


def test_velocity_of_a_constant_gradient_approaches_one_over_one_minus_mu():
    parameter = Parameter([0.0], "w")
    optimizer = SGD([parameter], learning_rate=1.0, momentum=0.9)
    previous = 0.0
    for _ in range(300):
        parameter.grad = [1.0]
        optimizer.step()
        step, previous = previous - parameter.value[0], parameter.value[0]
    assert step == pytest.approx(10.0, rel=1e-10)


def test_alternating_gradients_are_damped():
    """g = +1, -1, +1, ...: the velocity tends to +-1 / (1 + mu), smaller than 1."""
    parameter = Parameter([0.0], "w")
    optimizer = SGD([parameter], learning_rate=1.0, momentum=0.9)
    previous = 0.0
    for t in range(300):
        parameter.grad = [(-1.0) ** t]
        optimizer.step()
        step, previous = previous - parameter.value[0], parameter.value[0]
    assert abs(step) == pytest.approx(1 / 1.9, rel=1e-10)


def test_a_changed_learning_rate_acts_at_once_and_does_not_touch_the_velocity():
    parameter = parameter_with_grad([0.0], [1.0])
    optimizer = SGD([parameter], learning_rate=1.0, momentum=0.5)
    optimizer.step()                                  # v = 1, theta = -1
    optimizer.learning_rate = 0.1
    parameter.grad = [1.0]
    optimizer.step()                                  # v = 1.5, theta = -1 - 0.15
    assert parameter.value[0] == pytest.approx(-1.15, abs=1e-15)


def test_a_changed_momentum_acts_on_the_next_step():
    parameter = parameter_with_grad([0.0], [1.0])
    optimizer = SGD([parameter], learning_rate=1.0, momentum=0.5)
    optimizer.step()                                  # v = 1
    optimizer.momentum = 0.25
    parameter.grad = [1.0]
    optimizer.step()                                  # v = 0.25 + 1
    assert parameter.value[0] == -2.25


@pytest.mark.parametrize("nesterov", [False, True])
def test_momentum_set_to_zero_gives_plain_steps_and_keeps_the_velocities(nesterov):
    parameter = parameter_with_grad([0.0], [1.0])
    optimizer = SGD([parameter], learning_rate=1.0, momentum=0.5, nesterov=nesterov)
    optimizer.step()                                  # v = 1
    first = parameter.value[0]
    optimizer.momentum = 0.0
    parameter.grad = [3.0]
    optimizer.step()                                  # plain step of 3
    assert parameter.value[0] == first - 3.0
    optimizer.momentum = 0.5
    parameter.grad = [1.0]
    optimizer.step()                                  # v = 0.5 * 1 + 1: the old velocity
    expected_step = 1.0 + 0.5 * 1.5 if nesterov else 1.5
    assert parameter.value[0] == first - 3.0 - expected_step


def test_step_assigns_new_arrays_and_never_modifies_old_ones_with_momentum():
    parameter = parameter_with_grad([1.0, 2.0], [0.5, -0.5])
    optimizer = SGD([parameter], learning_rate=0.1, momentum=0.9, nesterov=True)
    old_values = []
    for _ in range(3):
        old_values.append(parameter.value)
        optimizer.step()
        parameter.grad = [0.5, -0.5]
    np.testing.assert_array_equal(old_values[0], [1.0, 2.0])
    assert all(a is not b for a, b in zip(old_values, old_values[1:]))


def test_a_failed_update_leaves_the_velocity_unchanged():
    """Overflow during the assignment: the next step continues from the old velocity."""
    parameter = parameter_with_grad([0.0], [1.0])
    optimizer = SGD([parameter], learning_rate=10.0, momentum=0.5)
    optimizer.step()                                  # v = 1, theta = -10
    parameter.grad = [1e308]
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        optimizer.step()                              # 10 * 1e308 overflows
    assert parameter.value[0] == -10.0
    parameter.grad = [1.0]
    optimizer.step()                                  # v = 0.5 * 1 + 1, not 0.5 * 1e308 + 1
    assert parameter.value[0] == -25.0


@pytest.mark.parametrize("seed", [3, 4])
def test_shape_and_dtype_are_preserved_with_momentum(seed):
    parameter = parameter_with_grad(rng(seed).normal(size=(2, 5)), rng(seed + 10).normal(size=(2, 5)))
    optimizer = SGD([parameter], learning_rate=0.1, momentum=0.9)
    for _ in range(3):
        optimizer.step()
        parameter.grad = np.ones((2, 5))
    assert parameter.value.shape == (2, 5) and parameter.value.dtype == np.float64


def descend_quadratic_with_momentum(curvature, learning_rate, momentum, nesterov, steps):
    parameter = Parameter([1.0], "theta")
    optimizer = SGD([parameter], learning_rate=learning_rate, momentum=momentum, nesterov=nesterov)
    for _ in range(steps):
        parameter.grad = curvature * parameter.value
        optimizer.step()
    return parameter.value[0]


@pytest.mark.parametrize("nesterov, limit", [
    (False, lambda mu: 2 * (1 + mu)),
    (True, lambda mu: 2 * (1 + mu) / (1 + 2 * mu)),
], ids=["classical", "nesterov"])
@pytest.mark.parametrize("momentum", [0.5, 0.9])
def test_quadratic_stability_limit(nesterov, limit, momentum):
    """On L = a theta^2 / 2, eta a must stay below 2(1 + mu) (classical)
    or 2(1 + mu) / (1 + 2 mu) (Nesterov); just below converges, just above diverges."""
    curvature = 4.0
    eta = limit(momentum) / curvature
    converging = descend_quadratic_with_momentum(curvature, 0.95 * eta, momentum, nesterov, 400)
    diverging = descend_quadratic_with_momentum(curvature, 1.05 * eta, momentum, nesterov, 400)
    assert abs(converging) < 1e-3 and abs(diverging) > 1e3


def steps_to_converge(momentum, learning_rate, nesterov=False, tolerance=1e-6, max_steps=5000):
    """Steps until both coordinates of L = (theta_1^2 + 100 theta_2^2) / 2 are below tolerance."""
    curvatures = np.array([1.0, 100.0])
    parameter = Parameter([1.0, 1.0], "theta")
    optimizer = SGD([parameter], learning_rate=learning_rate, momentum=momentum, nesterov=nesterov)
    for step in range(1, max_steps + 1):
        parameter.grad = curvatures * parameter.value
        optimizer.step()
        if np.all(np.abs(parameter.value) < tolerance):
            return step
    return max_steps + 1


def test_momentum_is_much_faster_on_an_ill_conditioned_quadratic():
    """Condition number 100: plain SGD shrinks the flat direction by 1 - 1/100 per step
    at best; heavy ball with its optimal eta and mu by about (sqrt(100) - 1) / (sqrt(100) + 1)."""
    plain = steps_to_converge(0.0, 1 / 100)
    heavy_ball = steps_to_converge(((10 - 1) / (10 + 1)) ** 2, 4 / (1 + 10) ** 2)
    nesterov = steps_to_converge(0.8, 1 / 100, nesterov=True)
    assert 1300 < plain <= 5000
    assert heavy_ball < plain / 10
    assert nesterov < plain / 3


def test_training_with_momentum_equals_the_manual_update():
    def build():
        g = rng(5)
        return Network([Dense(3, 4, random_generator=g), Tanh(), Dense(4, 2, random_generator=g)])

    X, Y = rng(6).normal(size=(5, 3)), rng(7).normal(size=(5, 2))
    with_optimizer, by_hand = build(), build()
    optimizer = SGD(with_optimizer.parameters, learning_rate=0.05, momentum=0.9, nesterov=True)
    velocities = [np.zeros_like(p.value) for p in by_hand.parameters]
    for _ in range(10):
        train_step(with_optimizer, MSE(), optimizer, X, Y)
        by_hand.backward(MSE().gradient(Y, by_hand.forward(X)))
        for i, parameter in enumerate(by_hand.parameters):
            velocities[i] = 0.9 * velocities[i] + parameter.grad
            parameter.value = parameter.value - 0.05 * (parameter.grad + 0.9 * velocities[i])
    for a, b in zip(with_optimizer.parameters, by_hand.parameters):
        np.testing.assert_allclose(a.value, b.value, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("nesterov", [False, True])
def test_xor_is_learned_faster_with_momentum(nesterov):
    def loss_after(steps, **kwargs):
        g = rng(0)
        network = Network([Dense(2, 8, random_generator=g), Tanh(), Dense(8, 1, random_generator=g), Sigmoid()])
        optimizer = SGD(network.parameters, learning_rate=0.1, **kwargs)
        for _ in range(steps):
            train_step(network, BinaryCrossentropy(), optimizer, X, Y)
        return BinaryCrossentropy().value(Y, network.forward(X))

    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = np.array([[0.0], [1.0], [1.0], [0.0]])
    with_momentum = loss_after(500, momentum=0.9, nesterov=nesterov)
    assert with_momentum < 0.05
    assert with_momentum < loss_after(500) / 5


# =============================================================================
# 8. Adaptive optimizers: construction
# =============================================================================
ADAPTIVE = [AdaGrad, RMSProp, Adam, AdamW]
# Tests whose expected values assume a step that depends on the gradient only:
# AdamW's weight decay also moves a parameter whose gradient is 0.
WITHOUT_DECAY = [AdaGrad, RMSProp, Adam]
STATE = {AdaGrad: "_sums", RMSProp: "_averages", Adam: "_states", AdamW: "_states"}

DEFAULTS = {
    AdaGrad: {"learning_rate": 0.01, "epsilon": 1e-10},
    RMSProp: {"learning_rate": 0.01, "rho": 0.99, "epsilon": 1e-8},
    Adam: {"learning_rate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
    AdamW: {"learning_rate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01},
}

# (class, hyperparameter, kind): "positive" means finite and > 0, "decay" means [0, 1),
# "non-negative" means finite and >= 0.
HYPERPARAMETERS = [
    (AdaGrad, "learning_rate", "positive"), (AdaGrad, "epsilon", "positive"),
    (RMSProp, "learning_rate", "positive"), (RMSProp, "rho", "decay"), (RMSProp, "epsilon", "positive"),
    (Adam, "learning_rate", "positive"), (Adam, "beta1", "decay"), (Adam, "beta2", "decay"),
    (Adam, "epsilon", "positive"),
    (AdamW, "learning_rate", "positive"), (AdamW, "beta1", "decay"), (AdamW, "beta2", "decay"),
    (AdamW, "epsilon", "positive"), (AdamW, "weight_decay", "non-negative"),
]

INVALID = {
    "positive": [(0, ValueError, "must be positive"), (-1e-3, ValueError, "must be positive"),
                 (-0.0, ValueError, "must be positive")],
    "decay": [(1, ValueError, r"must be in \[0, 1\), got 1.0"), (1.5, ValueError, r"must be in \[0, 1\)"),
              (-0.1, ValueError, r"must be in \[0, 1\)")],
    "non-negative": [(-1e-3, ValueError, "must be non-negative, got -0.001"),
                     (-1, ValueError, "must be non-negative")],
}
INVALID_ANY = [(float("nan"), ValueError, "must be finite"), (float("inf"), ValueError, "must be finite"),
               (True, TypeError, "must be a real number"), ("0.1", TypeError, "must be a real number"),
               (None, TypeError, "must be a real number")]

INVALID_CASES = [
    pytest.param(cls, name, bad, error, message, id=f"{cls.__name__}-{name}-{bad!r}")
    for cls, name, kind in HYPERPARAMETERS
    for bad, error, message in INVALID[kind] + INVALID_ANY
]


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_adaptive_defaults(cls):
    optimizer = cls([Parameter([1.0], "w")])
    for name, value in DEFAULTS[cls].items():
        assert getattr(optimizer, name) == value and type(getattr(optimizer, name)) is float


@pytest.mark.parametrize("cls, name, kind", HYPERPARAMETERS)
@pytest.mark.parametrize("value", [np.float32(0.5), np.int64(0), 0.25])
def test_valid_hyperparameters_are_stored_as_python_floats(cls, name, kind, value):
    if kind == "positive" and value == 0:
        value = np.int64(2)
    optimizer = cls([Parameter([1.0], "w")], **{name: value})
    assert getattr(optimizer, name) == float(value) and type(getattr(optimizer, name)) is float


@pytest.mark.parametrize("cls, name, bad, error, message", INVALID_CASES)
def test_invalid_hyperparameters_are_rejected_and_named(cls, name, bad, error, message):
    with pytest.raises(error, match=f"{name} {message}"):
        cls([Parameter([1.0], "w")], **{name: bad})


@pytest.mark.parametrize("cls", ADAPTIVE)
@pytest.mark.parametrize("bad, error, message", INVALID["positive"] + INVALID_ANY)
def test_invalid_learning_rate_assignment_keeps_the_old_value(cls, bad, error, message):
    optimizer = cls([Parameter([1.0], "w")], learning_rate=0.3)
    with pytest.raises(error, match=f"learning_rate {message}"):
        optimizer.learning_rate = bad
    assert optimizer.learning_rate == 0.3


@pytest.mark.parametrize("cls, name", [(cls, name) for cls, name, _ in HYPERPARAMETERS if name != "learning_rate"])
def test_other_hyperparameters_are_read_only(cls, name):
    optimizer = cls([Parameter([1.0], "w")])
    with pytest.raises(AttributeError):
        setattr(optimizer, name, 0.5)
    assert getattr(optimizer, name) == DEFAULTS[cls][name]


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_adaptive_parameters_are_checked_first(cls):
    with pytest.raises(ValueError, match="at least one parameter"):
        cls([], learning_rate=-1.0, epsilon=-1.0)
    with pytest.raises(TypeError, match="single Parameter"):
        cls(Parameter([1.0], "w"))


@pytest.mark.parametrize("cls, names", [
    (AdaGrad, ["learning_rate", "epsilon"]),
    (RMSProp, ["learning_rate", "rho", "epsilon"]),
    (Adam, ["learning_rate", "beta1", "beta2", "epsilon"]),
    (AdamW, ["learning_rate", "beta1", "beta2", "epsilon", "weight_decay"]),
])
def test_hyperparameters_are_checked_in_the_order_of_the_arguments(cls, names):
    bad = {"learning_rate": -1.0, "rho": 2.0, "beta1": 2.0, "beta2": 2.0, "epsilon": -1.0, "weight_decay": -1.0}
    for i, name in enumerate(names):
        with pytest.raises(ValueError, match=f"^{name} "):
            cls([Parameter([1.0], "w")], **{n: bad[n] for n in names[i:]})


@pytest.mark.parametrize("cls, expected", [
    (AdaGrad, "AdaGrad(learning_rate=0.01, epsilon=1e-10, n_parameters=2)"),
    (RMSProp, "RMSProp(learning_rate=0.01, rho=0.99, epsilon=1e-08, n_parameters=2)"),
    (Adam, "Adam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, n_parameters=2)"),
    (AdamW, "AdamW(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, "
            "weight_decay=0.01, n_parameters=2)"),
])
def test_adaptive_repr(cls, expected):
    assert repr(cls([Parameter([1.0], "a"), Parameter([2.0], "b")])) == expected


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_adaptive_step_needs_every_gradient(cls):
    a, b = parameter_with_grad([1.0], [1.0], "a"), Parameter([2.0], "b")
    optimizer = cls([a, b])
    with pytest.raises(RuntimeError, match="'b' has no gradient"):
        optimizer.step()
    assert a.value[0] == 1.0 and b.value[0] == 2.0


@pytest.mark.parametrize("zero", [0, 0.0, -0.0, np.float64(0.0)])
def test_adamw_accepts_zero_weight_decay(zero):
    assert AdamW([Parameter([1.0], "w")], weight_decay=zero).weight_decay == 0.0


def test_adamw_is_an_adam():
    assert isinstance(AdamW([Parameter([1.0], "w")]), Adam)


# =============================================================================
# 9. Adaptive optimizers: the update rules
# =============================================================================
def reference_adagrad(values, gradients, learning_rates, epsilon):
    """Textbook AdaGrad (Duchi et al., diagonal version) with zero-initialized sums."""
    values = [np.array(v, dtype=float) for v in values]
    sums = [np.zeros_like(v) for v in values]
    for step_gradients, eta in zip(gradients, learning_rates):
        for i, g in enumerate(step_gradients):
            sums[i] = sums[i] + g * g
            values[i] = values[i] - eta * g / (np.sqrt(sums[i]) + epsilon)
    return values


def reference_rmsprop(values, gradients, learning_rates, rho, epsilon):
    """Textbook RMSProp with zero-initialized averages, written independently."""
    values = [np.array(v, dtype=float) for v in values]
    averages = [np.zeros_like(v) for v in values]
    for step_gradients, eta in zip(gradients, learning_rates):
        for i, g in enumerate(step_gradients):
            averages[i] = rho * averages[i] + (1 - rho) * g * g
            values[i] = values[i] - eta * g / (np.sqrt(averages[i]) + epsilon)
    return values


def reference_adam(values, gradients, learning_rates, beta1, beta2, epsilon, weight_decay=0.0):
    """Textbook Adam (Kingma and Ba, Algorithm 1) with one global step count.

    With weight_decay > 0 it is AdamW (Loshchilov and Hutter, Algorithm 2 with
    the PyTorch convention): the decay of the old value is added to the step.
    """
    values = [np.array(v, dtype=float) for v in values]
    first = [np.zeros_like(v) for v in values]
    second = [np.zeros_like(v) for v in values]
    for t, (step_gradients, eta) in enumerate(zip(gradients, learning_rates), start=1):
        for i, g in enumerate(step_gradients):
            first[i] = beta1 * first[i] + (1 - beta1) * g
            second[i] = beta2 * second[i] + (1 - beta2) * g * g
            m_hat = first[i] / (1 - beta1**t)
            s_hat = second[i] / (1 - beta2**t)
            values[i] = values[i] - eta * (m_hat / (np.sqrt(s_hat) + epsilon) + weight_decay * values[i])
    return values


def run_optimizer(optimizer, parameters, gradients, learning_rates=None):
    for t, step_gradients in enumerate(gradients):
        if learning_rates is not None:
            optimizer.learning_rate = learning_rates[t]
        for parameter, grad in zip(parameters, step_gradients):
            parameter.grad = grad
        optimizer.step()


def random_problem(seed, steps=12, shapes=((3, 2), (2,), (1, 4))):
    g = rng(seed)
    start = [g.normal(size=shape) for shape in shapes]
    gradients = [[g.normal(size=shape) for shape in shapes] for _ in range(steps)]
    return start, gradients


def run_constant(cls, grad, steps=3, **kwargs):
    parameter = Parameter([0.0], "w")
    optimizer = cls([parameter], **kwargs)
    trajectory = []
    for _ in range(steps):
        parameter.grad = [grad]
        optimizer.step()
        trajectory.append(parameter.value[0])
    return trajectory


def test_adagrad_hand_example():
    """eta = 0.01, g = 1: s = 1, 2, 3, so the steps are 0.01 / sqrt(t)."""
    expected = np.cumsum([-0.01 / (np.sqrt(t) + 1e-10) for t in [1, 2, 3]])
    np.testing.assert_allclose(run_constant(AdaGrad, 1.0), expected, rtol=1e-13)
    np.testing.assert_allclose(run_constant(AdaGrad, 1.0), [-0.01, -0.0170710678, -0.0228445705], rtol=1e-9)


def test_adagrad_first_step_is_the_learning_rate_in_every_element():
    grad = np.array([1e-4, -3.0, 250.0, 0.5])
    parameter = parameter_with_grad(np.zeros(4), grad)
    AdaGrad([parameter], learning_rate=0.01).step()
    np.testing.assert_allclose(parameter.value, -0.01 * grad / (np.abs(grad) + 1e-10), rtol=1e-12)


def test_adagrad_steps_shrink_as_one_over_sqrt_t_and_never_recover():
    """The sum never forgets: steps keep shrinking, and after large gradients small ones
    move the parameter far less than in RMSProp, whose average forgets them."""
    trajectory = run_constant(AdaGrad, -3.0, steps=100, learning_rate=0.1, epsilon=1e-300)
    steps = np.diff([0.0] + trajectory)
    np.testing.assert_allclose(steps, 0.1 / np.sqrt(np.arange(1, 101)), rtol=1e-12)

    def last_step(cls, **kwargs):
        parameter = Parameter([0.0], "w")
        optimizer = cls([parameter], learning_rate=0.1, **kwargs)
        run_optimizer(optimizer, [parameter], [[[100.0]]] * 50 + [[[1.0]]] * 500)
        before = parameter.value[0]
        run_optimizer(optimizer, [parameter], [[[1.0]]])
        return before - parameter.value[0]

    assert last_step(AdaGrad) < 1e-3                       # 0.1 * 1 / sqrt(50 * 100**2 + 501)
    assert last_step(RMSProp, rho=0.9) == pytest.approx(0.1, rel=1e-6)


def test_rmsprop_hand_example():
    """eta = 0.01, rho = 0.99, g = 1: s = 0.01, 0.0199, 0.029701."""
    expected, theta = [], 0.0
    for s in [0.01, 0.0199, 0.029701]:
        theta -= 0.01 / (np.sqrt(s) + 1e-8)
        expected.append(theta)
    np.testing.assert_allclose(run_constant(RMSProp, 1.0), expected, rtol=1e-13)


def test_rmsprop_first_step_is_learning_rate_over_sqrt_one_minus_rho():
    """s = (1 - rho) g^2, so the first step is eta / sqrt(1 - rho) whatever g is."""
    for grad in [1e-3, 1.0, -250.0]:
        step = run_constant(RMSProp, grad, steps=1, learning_rate=0.01, rho=0.99, epsilon=1e-300)[0]
        assert step == pytest.approx(-np.sign(grad) * 0.1, rel=1e-12)


def test_adam_hand_example():
    """With a constant gradient the bias correction is exact: m_hat = g, s_hat = g^2."""
    trajectory = run_constant(Adam, 2.0, learning_rate=0.1)
    np.testing.assert_allclose(trajectory, [-0.1, -0.2, -0.3], rtol=1e-8)
    assert trajectory[0] == -0.1 * 2.0 / (2.0 + 1e-8)


def test_adam_first_step_is_the_learning_rate_in_every_element():
    """Bias correction: m_hat = g, s_hat = g^2 after one step, so the step is eta * g / (|g| + eps)."""
    grad = np.array([1e-4, -3.0, 250.0, 0.5])
    parameter = parameter_with_grad(np.zeros(4), grad)
    Adam([parameter], learning_rate=0.01).step()
    np.testing.assert_allclose(parameter.value, -0.01 * grad / (np.abs(grad) + 1e-8), rtol=1e-12)


def test_adamw_hand_example_pure_decay():
    """g = 0: the Adam step is 0, so theta <- theta * (1 - eta * lambda)."""
    parameter = Parameter([1.0], "w")
    optimizer = AdamW([parameter], learning_rate=0.1, weight_decay=0.5)
    trajectory = []
    for _ in range(3):
        parameter.grad = [0.0]
        optimizer.step()
        trajectory.append(parameter.value[0])
    np.testing.assert_allclose(trajectory, [0.95, 0.9025, 0.857375], rtol=1e-15)


def test_adamw_decays_the_old_value_in_the_same_step():
    """theta = 1, g = 2, eta = 0.1, lambda = 0.5: 1 - 0.1 * (1 + 0.5 * 1) = 0.85.
    Decaying the value after the Adam step would give 0.9 * 0.95 = 0.855."""
    parameter = parameter_with_grad([1.0], [2.0])
    AdamW([parameter], learning_rate=0.1, weight_decay=0.5, epsilon=1e-300).step()
    assert parameter.value[0] == pytest.approx(0.85, rel=1e-15)


def test_adamw_decay_does_not_depend_on_the_gradient():
    """Decoupled: every element shrinks by the same fraction, while the Adam step is about eta
    whatever the gradient. L2 in the gradient would be divided by sqrt(s_hat) instead."""
    values = np.array([2.0, 2.0, 2.0])
    grad = np.array([1e-3, 1.0, 1e3])
    decayed, plain = parameter_with_grad(values, grad), parameter_with_grad(values, grad)
    AdamW([decayed], learning_rate=0.1, weight_decay=0.2).step()
    Adam([plain], learning_rate=0.1).step()
    np.testing.assert_allclose(plain.value - decayed.value, 0.1 * 0.2 * values, rtol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adamw_with_zero_weight_decay_is_exactly_adam(seed):
    start, gradients = random_problem(seed)
    trajectories = []
    for cls, kwargs in [(Adam, {}), (AdamW, {"weight_decay": 0.0})]:
        parameters = [Parameter(v, f"p{i}") for i, v in enumerate(start)]
        run_optimizer(cls(parameters, learning_rate=0.01, **kwargs), parameters, gradients)
        trajectories.append([p.value for p in parameters])
    for a, b in zip(*trajectories):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adagrad_matches_a_reference_implementation(seed):
    start, gradients = random_problem(seed)
    learning_rates = [0.01] * 6 + [0.003] * 6
    parameters = [Parameter(v, f"p{i}") for i, v in enumerate(start)]
    run_optimizer(AdaGrad(parameters, epsilon=1e-6), parameters, gradients, learning_rates)
    for parameter, value in zip(parameters, reference_adagrad(start, gradients, learning_rates, 1e-6)):
        np.testing.assert_allclose(parameter.value, value, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("weight_decay", [0.01, 0.5])
def test_adamw_matches_a_reference_implementation(seed, weight_decay):
    start, gradients = random_problem(seed)
    learning_rates = [0.01] * 6 + [0.003] * 6
    parameters = [Parameter(v, f"p{i}") for i, v in enumerate(start)]
    optimizer = AdamW(parameters, beta1=0.8, beta2=0.95, epsilon=1e-6, weight_decay=weight_decay)
    run_optimizer(optimizer, parameters, gradients, learning_rates)
    expected = reference_adam(start, gradients, learning_rates, 0.8, 0.95, 1e-6, weight_decay)
    for parameter, value in zip(parameters, expected):
        np.testing.assert_allclose(parameter.value, value, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rmsprop_matches_a_reference_implementation(seed):
    start, gradients = random_problem(seed)
    learning_rates = [0.01] * 6 + [0.003] * 6                    # a schedule halfway
    parameters = [Parameter(v, f"p{i}") for i, v in enumerate(start)]
    optimizer = RMSProp(parameters, rho=0.9, epsilon=1e-6)
    run_optimizer(optimizer, parameters, gradients, learning_rates)
    for parameter, value in zip(parameters, reference_rmsprop(start, gradients, learning_rates, 0.9, 1e-6)):
        np.testing.assert_allclose(parameter.value, value, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("beta1, beta2", [(0.9, 0.999), (0.5, 0.8), (0.0, 0.99)])
def test_adam_matches_a_reference_implementation(seed, beta1, beta2):
    start, gradients = random_problem(seed)
    learning_rates = [0.01] * 6 + [0.003] * 6
    parameters = [Parameter(v, f"p{i}") for i, v in enumerate(start)]
    optimizer = Adam(parameters, beta1=beta1, beta2=beta2, epsilon=1e-6)
    run_optimizer(optimizer, parameters, gradients, learning_rates)
    expected = reference_adam(start, gradients, learning_rates, beta1, beta2, 1e-6)
    for parameter, value in zip(parameters, expected):
        np.testing.assert_allclose(parameter.value, value, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("cls", ADAPTIVE)
@pytest.mark.parametrize("scale", [1e-3, 1e4])
def test_scaling_the_gradients_does_not_change_the_steps(cls, scale):
    """The step divides by the root mean square, so it does not depend on the scale of g."""
    start, gradients = random_problem(5, steps=8)
    trajectories = []
    for factor in [1.0, scale]:
        parameters = [Parameter(v, f"p{i}") for i, v in enumerate(start)]
        optimizer = cls(parameters, learning_rate=0.01, epsilon=1e-300)
        run_optimizer(optimizer, parameters, [[factor * g for g in step] for step in gradients])
        trajectories.append([p.value for p in parameters])
    for a, b in zip(*trajectories):
        np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("cls", WITHOUT_DECAY)
def test_a_zero_gradient_gives_a_zero_step_thanks_to_epsilon(cls):
    parameter = parameter_with_grad([1.0, 2.0], [0.0, 1.0])
    optimizer = cls([parameter])
    optimizer.step()
    parameter.grad = [0.0, 1.0]
    optimizer.step()
    assert parameter.value[0] == 1.0 and parameter.value[1] < 2.0


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_epsilon_is_added_outside_the_square_root(cls):
    """A tiny gradient with a large epsilon: the step is about eta * g / epsilon (PyTorch)."""
    trajectory = run_constant(cls, 1e-6, steps=1, learning_rate=1.0, epsilon=1.0)
    root = np.sqrt(0.01) * 1e-6 if cls is RMSProp else 1e-6    # sqrt(s), or sqrt(s_hat) = |g|
    assert trajectory[0] == pytest.approx(-1e-6 / (root + 1.0), rel=1e-12)


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_each_parameter_has_its_own_state(cls):
    """Parameter b gets the same gradients as a lone parameter would: a's do not leak into it."""
    start, gradients = random_problem(7, steps=5, shapes=((2,), (2,)))
    a, b = Parameter(start[0], "a"), Parameter(start[1], "b")
    run_optimizer(cls([a, b]), [a, b], gradients)
    alone = Parameter(start[1], "b")
    run_optimizer(cls([alone]), [alone], [[step[1]] for step in gradients])
    np.testing.assert_array_equal(b.value, alone.value)


@pytest.mark.parametrize("cls", WITHOUT_DECAY)
def test_two_optimizers_on_the_same_parameter_keep_separate_states(cls):
    together = Parameter([0.0], "w")
    first, second = cls([together]), cls([together])
    together.grad = [1.0]
    first.step()
    together.grad = [1.0]
    second.step()                     # its own first step
    single = run_constant(cls, 1.0, steps=1)[0]
    assert together.value[0] == 2 * single


@pytest.mark.parametrize("cls, state", STATE.items())
def test_state_is_created_lazily(cls, state):
    parameter = parameter_with_grad([1.0], [1.0])
    optimizer = cls([parameter])
    assert getattr(optimizer, state) == {}
    optimizer.step()
    assert list(getattr(optimizer, state)) == [parameter]


@pytest.mark.parametrize("cls", [Adam, AdamW])
def test_adam_counts_steps_per_parameter(cls):
    parameter = parameter_with_grad([1.0], [1.0])
    optimizer = cls([parameter])
    for expected in [1, 2, 3]:
        optimizer.step()
        parameter.grad = [1.0]
        assert optimizer._states[parameter][2] == expected


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_a_failed_update_leaves_value_and_state_unchanged(cls):
    """The overflow happens in the assignment, after the new state has been computed."""
    parameter = parameter_with_grad([-1.7e308], [1.0])
    optimizer = cls([parameter], learning_rate=1.0)
    optimizer.step()
    state_name = STATE[cls]
    before = getattr(optimizer, state_name)[parameter]
    # Copies as well: the same object could still have been modified in place.
    before_copy = [np.copy(x) for x in before] if isinstance(before, tuple) else np.copy(before)
    value = parameter.value
    optimizer.learning_rate = 1e308
    parameter.grad = [1.0]
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        optimizer.step()
    assert parameter.value is value
    after = getattr(optimizer, state_name)[parameter]
    assert after is before
    for a, b in zip(after if isinstance(after, tuple) else [after],
                    before_copy if isinstance(before, tuple) else [before_copy]):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_adaptive_steps_assign_new_arrays_and_never_modify_old_ones(cls):
    parameter = parameter_with_grad([1.0, 2.0], [0.5, -0.5])
    optimizer = cls([parameter], learning_rate=0.1)
    old_values = []
    for _ in range(3):
        old_values.append(parameter.value)
        optimizer.step()
        parameter.grad = [0.5, -0.5]
    np.testing.assert_array_equal(old_values[0], [1.0, 2.0])
    assert all(a is not b for a, b in zip(old_values, old_values[1:]))
    assert parameter.value.shape == (2,) and parameter.value.dtype == np.float64


@pytest.mark.parametrize("cls", ADAPTIVE)
def test_gradients_are_cleared_and_reused_gradients_rejected(cls):
    parameter = parameter_with_grad([1.0], [1.0])
    optimizer = cls([parameter])
    optimizer.step()
    assert parameter.grad is None
    with pytest.raises(RuntimeError, match="call backward"):
        optimizer.step()


def steps_on_quadratic(cls, curvatures, tolerance=1e-6, max_steps=20000, **kwargs):
    parameter = Parameter(np.ones(len(curvatures)), "theta")
    optimizer = cls([parameter], **kwargs)
    for step in range(1, max_steps + 1):
        parameter.grad = np.asarray(curvatures) * parameter.value
        optimizer.step()
        if np.all(np.abs(parameter.value) < tolerance):
            return step
    return None


@pytest.mark.parametrize("cls, learning_rate", [(AdaGrad, 0.3), (Adam, 0.05), (RMSProp, 0.01), (AdamW, 0.05)])
def test_convergence_does_not_depend_on_the_condition_number(cls, learning_rate):
    """Each coordinate is scaled by its own gradient size, so curvatures 1, 100 and 10^4
    need the same number of steps; plain SGD needs about kappa times more."""
    counts = [steps_on_quadratic(cls, [1.0, c], learning_rate=learning_rate) for c in [1.0, 100.0, 1e4]]
    assert counts[0] is not None and counts[0] < 500
    assert counts[0] == counts[1] == counts[2]
    assert steps_on_quadratic(SGD, [1.0, 1e4], learning_rate=1e-4) is None


@pytest.mark.parametrize("cls, kwargs", [
    (AdaGrad, {"learning_rate": 0.01}),
    (RMSProp, {"learning_rate": 0.01, "rho": 0.9}),
    (Adam, {"learning_rate": 0.01, "beta1": 0.8, "beta2": 0.95}),
    (AdamW, {"learning_rate": 0.01, "beta1": 0.8, "beta2": 0.95, "weight_decay": 0.3}),
])
def test_training_a_network_equals_the_reference(cls, kwargs):
    def build():
        g = rng(5)
        return Network([Dense(3, 4, random_generator=g), Tanh(), Dense(4, 2, random_generator=g)])

    X, Y = rng(6).normal(size=(5, 3)), rng(7).normal(size=(5, 2))
    network, by_hand = build(), build()
    optimizer = cls(network.parameters, **kwargs)
    state = [[np.zeros_like(p.value), np.zeros_like(p.value)] for p in by_hand.parameters]
    for t in range(1, 11):
        train_step(network, MSE(), optimizer, X, Y)
        by_hand.backward(MSE().gradient(Y, by_hand.forward(X)))
        for (m, s), parameter in zip(state, by_hand.parameters):
            g = parameter.grad
            if cls is AdaGrad:
                s[:] = s + g * g
                step = g / (np.sqrt(s) + 1e-10)
            elif cls is RMSProp:
                s[:] = 0.9 * s + 0.1 * g * g
                step = g / (np.sqrt(s) + 1e-8)
            else:
                m[:] = 0.8 * m + 0.2 * g
                s[:] = 0.95 * s + 0.05 * g * g
                step = (m / (1 - 0.8**t)) / (np.sqrt(s / (1 - 0.95**t)) + 1e-8)
                if cls is AdamW:
                    step = step + 0.3 * parameter.value
            parameter.value = parameter.value - 0.01 * step
    for a, b in zip(network.parameters, by_hand.parameters):
        np.testing.assert_allclose(a.value, b.value, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("cls, learning_rate", [(AdaGrad, 0.3), (Adam, 0.05), (RMSProp, 0.01), (AdamW, 0.05)])
def test_xor_is_learned_faster_than_with_plain_sgd(cls, learning_rate):
    def loss_after(optimizer_class, **kwargs):
        g = rng(0)
        network = Network([Dense(2, 8, random_generator=g), Tanh(), Dense(8, 1, random_generator=g), Sigmoid()])
        optimizer = optimizer_class(network.parameters, **kwargs)
        for _ in range(300):
            train_step(network, BinaryCrossentropy(), optimizer, X, Y)
        return BinaryCrossentropy().value(Y, network.forward(X))

    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = np.array([[0.0], [1.0], [1.0], [0.0]])
    adaptive = loss_after(cls, learning_rate=learning_rate)
    assert adaptive < 0.01
    assert adaptive < loss_after(SGD, learning_rate=0.1) / 20


# =============================================================================
# 10. Working in place on new arrays only
# =============================================================================
EVERY = {
    "sgd": lambda p: SGD(p, 0.1), "momentum": lambda p: SGD(p, 0.1, 0.9),
    "nesterov": lambda p: SGD(p, 0.1, 0.9, True), "adagrad": AdaGrad, "rmsprop": RMSProp, "adam": Adam,
    "adamw": AdamW,
}


def stored_arrays(optimizer):
    """Every array of the optimizer's state."""
    found = []
    for state in vars(optimizer).values():
        if isinstance(state, dict):
            for entry in state.values():
                found += [a for a in (entry if isinstance(entry, tuple) else (entry,)) if isinstance(a, np.ndarray)]
    return found


@pytest.mark.parametrize("name", EVERY)
def test_a_step_never_writes_into_arrays_of_earlier_steps(name):
    parameter = Parameter([1.0, -2.0, 3.0], "w")
    optimizer = EVERY[name]([parameter])
    seen = []
    for t in range(4):
        gradient = np.array([0.5, -1.0, 2.0]) * (t + 1)
        parameter.grad = gradient
        seen += [(a, a.copy()) for a in [gradient, parameter.grad, parameter.value, *stored_arrays(optimizer)]]
        optimizer.step()
        assert not any(np.shares_memory(parameter.value, a) for a in stored_arrays(optimizer))
    for array, copy in seen:
        np.testing.assert_array_equal(array, copy)


@pytest.mark.parametrize("name", EVERY)
def test_scalar_parameters_equal_one_element_arrays(name):
    scalar, vector = Parameter(1.5, "s"), Parameter([1.5], "v")
    first, second = EVERY[name]([scalar]), EVERY[name]([vector])
    for g in [0.3, -2.0, 0.7]:
        scalar.grad, vector.grad = g, [g]
        first.step()
        second.step()
        assert scalar.value.shape == () and scalar.value == vector.value[0]


@pytest.mark.parametrize("name, arrays", [
    ("sgd", 1), ("momentum", 2), ("nesterov", 2), ("adagrad", 3), ("rmsprop", 3), ("adam", 4), ("adamw", 4)])
def test_a_step_allocates_only_a_few_arrays(name, arrays):
    parameter = Parameter(np.ones(100_000), "w")
    optimizer = EVERY[name]([parameter])
    for _ in range(2):                                 # the second step has a state already
        parameter.grad = np.ones(100_000)
        tracemalloc.start()
        try:
            optimizer.step()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < (arrays + 0.5) * 800_000
