"""Tests of ParameterGroup and of optimizers with groups (src/mlkit/optimizers.py).

Sections:
    1. ParameterGroup: stored values and validation.
    2. Optimizers with groups: the collection of parameters.
    3. The learning-rate factor.
    4. The weight decay of a group (AdamW).
    5. End to end.
"""

import numpy as np
import pytest

from mlkit.losses import MSE
from mlkit.neural_network.activations import Tanh
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network
from mlkit.neural_network.training import fit
from mlkit.optimizers import SGD, AdaGrad, Adam, AdamW, ParameterGroup, RMSProp
from mlkit.parameter import Parameter

# name -> function (parameters, learning_rate) that builds the optimizer
EVERY = {
    "sgd": SGD,
    "momentum": lambda p, lr: SGD(p, lr, momentum=0.9),
    "nesterov": lambda p, lr: SGD(p, lr, momentum=0.9, nesterov=True),
    "adagrad": AdaGrad, "rmsprop": RMSProp, "adam": Adam, "adamw": AdamW,
}


def parameters(count=3):
    return [Parameter([1.0 + i, -2.0], f"p{i}") for i in range(count)]


def run(optimizer, steps=3, learning_rates=None):
    """A few steps with fixed gradients; returns the final values."""
    for t in range(steps):
        if learning_rates is not None:
            optimizer.learning_rate = learning_rates[t]
        for parameter in optimizer.parameters:
            parameter.grad = np.array([0.5, -1.0]) * (t + 1)
        optimizer.step()
    return [parameter.value for parameter in optimizer.parameters]


# =============================================================================
# 1. ParameterGroup
# =============================================================================
def test_a_group_stores_its_settings():
    a, b = parameters(2)
    group = ParameterGroup((p for p in [a, b]), learning_rate_factor=2, weight_decay=0)
    assert type(group.parameters) is tuple and group.parameters[0] is a and group.parameters[1] is b
    assert type(group.learning_rate_factor) is float and group.learning_rate_factor == 2.0
    assert type(group.weight_decay) is float and group.weight_decay == 0.0


def test_defaults_mean_the_settings_of_the_optimizer():
    group = ParameterGroup([])
    assert group.parameters == () and group.learning_rate_factor == 1.0 and group.weight_decay is None


@pytest.mark.parametrize("name", ["learning_rate_factor", "weight_decay"])
@pytest.mark.parametrize("bad, error", [(-0.1, ValueError), (np.nan, ValueError), (np.inf, ValueError),
                                        (True, TypeError), ("0.1", TypeError), ([0.1], TypeError)])
def test_invalid_settings_are_rejected(name, bad, error):
    with pytest.raises(error, match=name):
        ParameterGroup(parameters(), **{name: bad})


@pytest.mark.parametrize("bad, error", [(0, ValueError), (None, TypeError)])
def test_the_factor_must_be_a_positive_number(bad, error):
    with pytest.raises(error, match="learning_rate_factor"):
        ParameterGroup(parameters(), learning_rate_factor=bad)


@pytest.mark.parametrize("bad", [Parameter([1.0], "w"), 3, None])
def test_the_parameters_must_be_iterable(bad):
    with pytest.raises(TypeError, match="iterable"):
        ParameterGroup(bad)


def test_settings_are_keyword_only_and_read_only():
    with pytest.raises(TypeError):
        ParameterGroup(parameters(), 0.5)
    group = ParameterGroup(parameters())
    for name in ("parameters", "learning_rate_factor", "weight_decay"):
        with pytest.raises(AttributeError):
            setattr(group, name, None)


# =============================================================================
# 2. The collection of parameters
# =============================================================================
@pytest.mark.parametrize("name", EVERY)
def test_groups_are_flattened_in_order(name):
    a, b, c = parameters()
    optimizer = EVERY[name]([ParameterGroup([a, b]), c], 0.1)
    assert type(optimizer.parameters) is tuple and optimizer.parameters == (a, b, c)
    optimizer = EVERY[name]([c, ParameterGroup([]), ParameterGroup([b, a])], 0.1)
    assert optimizer.parameters == (c, b, a)


def test_groups_may_come_from_a_generator():
    a, b, c = parameters()
    assert SGD(ParameterGroup([p]) for p in (a, b, c)).parameters == (a, b, c)


@pytest.mark.parametrize("empty", [lambda: [], lambda: [ParameterGroup([])],
                                   lambda: [ParameterGroup([]), ParameterGroup([])]])
def test_at_least_one_parameter_is_needed(empty):
    with pytest.raises(ValueError, match="at least one parameter"):
        SGD(empty())


def test_the_same_parameter_twice_is_rejected_across_groups():
    a, b, _ = parameters()
    for collection in ([ParameterGroup([a]), ParameterGroup([b, a])], [ParameterGroup([a]), a], [ParameterGroup([a, a])]):
        with pytest.raises(ValueError, match="same Parameter twice"):
            SGD(collection)


@pytest.mark.parametrize("bad", [np.ones(2), [1.0], "w", None])
def test_other_objects_are_rejected_also_inside_a_group(bad):
    for collection in ([ParameterGroup([bad])], [*parameters(), bad], [ParameterGroup([ParameterGroup(parameters())])]):
        with pytest.raises(TypeError, match="expected Parameter"):
            SGD(collection)


def test_a_single_group_needs_a_list():
    with pytest.raises(TypeError, match="iterable"):
        SGD(ParameterGroup(parameters()))


# =============================================================================
# 3. The learning-rate factor
# =============================================================================
def test_hand_example():
    """theta - lr * factor * g: 1 - 0.1 * 1 * 2 = 0.8 and 1 - 0.1 * 0.5 * 2 = 0.9."""
    a, b, c = (Parameter([1.0], name) for name in "abc")
    optimizer = SGD([a, ParameterGroup([b]), ParameterGroup([c], learning_rate_factor=0.5)], learning_rate=0.1)
    for parameter in (a, b, c):
        parameter.grad = [2.0]
    optimizer.step()
    np.testing.assert_allclose([a.value[0], b.value[0], c.value[0]], [0.8, 0.8, 0.9], rtol=1e-15)
    assert a.grad is None and c.grad is None


@pytest.mark.parametrize("name", EVERY)
def test_a_factor_equals_an_optimizer_with_that_learning_rate(name):
    """Each group behaves as if it had an optimizer of its own; factors are powers of 2, so bit for bit."""
    schedule = [0.125, 0.0625, 0.25]
    first, second, third = parameters()
    values = run(EVERY[name]([first, ParameterGroup([second], learning_rate_factor=0.5),
                              ParameterGroup([third], learning_rate_factor=4.0)], 1.0), learning_rates=schedule)
    for index, factor in enumerate([1.0, 0.5, 4.0]):
        alone = run(EVERY[name]([parameters()[index]], 1.0), learning_rates=[lr * factor for lr in schedule])
        np.testing.assert_array_equal(values[index], alone[0])


@pytest.mark.parametrize("name", EVERY)
def test_groups_without_settings_change_nothing(name):
    plain = run(EVERY[name](parameters(), 0.1))
    a, b, c = parameters()
    for first, second in zip(plain, run(EVERY[name]([ParameterGroup([a, b]), ParameterGroup([c])], 0.1))):
        np.testing.assert_array_equal(first, second)


def test_the_learning_rate_of_the_optimizer_is_not_changed():
    optimizer = SGD([ParameterGroup(parameters(), learning_rate_factor=0.5)], learning_rate=0.1)
    run(optimizer)
    assert optimizer.learning_rate == 0.1


# =============================================================================
# 4. Weight decay
# =============================================================================
def test_weight_decay_per_group():
    """With a zero gradient only the decay is left: theta * (1 - 0.1 * decay)."""
    cases = {"plain": 0.5, "default": 0.5, "none": 0.0, "own": 0.2}
    made = {name: Parameter([1.0], name) for name in cases}
    optimizer = AdamW([made["plain"], ParameterGroup([made["default"]]),
                       ParameterGroup([made["none"]], weight_decay=0.0),
                       ParameterGroup([made["own"]], weight_decay=0.2)], learning_rate=0.1, weight_decay=0.5)
    for parameter in made.values():
        parameter.grad = [0.0]
    optimizer.step()
    for name, decay in cases.items():
        np.testing.assert_allclose(made[name].value, [1 - 0.1 * decay], rtol=1e-15, err_msg=name)


def test_the_factor_scales_the_decay_too():
    parameter = Parameter([1.0], "w")
    parameter.grad = [0.0]
    AdamW([ParameterGroup([parameter], learning_rate_factor=0.5, weight_decay=0.2)], 0.1, weight_decay=0.7).step()
    np.testing.assert_allclose(parameter.value, [1 - 0.1 * 0.5 * 0.2], rtol=1e-15)


@pytest.mark.parametrize("name", [name for name in EVERY if name != "adamw"])
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_weight_decay_is_rejected_where_it_would_be_ignored(name, weight_decay):
    a, b, _ = parameters()
    with pytest.raises(ValueError, match="weight_decay"):
        EVERY[name]([a, ParameterGroup([b], weight_decay=weight_decay)], 0.1)


# =============================================================================
# 5. End to end
# =============================================================================
def test_adamw_without_decay_of_the_biases():
    """The biases follow Adam exactly in the first step, the weights AdamW."""
    def network_and_groups(make_optimizer):
        g = np.random.default_rng(0)
        network = Network([Dense(3, 5, random_generator=g, bias_initializer=lambda s, g: g.normal(size=s)), Tanh(),
                           Dense(5, 1, random_generator=g, bias_initializer=lambda s, g: g.normal(size=s))])
        X = np.random.default_rng(1).normal(size=(20, 3))
        fit(network, MSE(), make_optimizer(network.parameters), X, X[:, :1], epochs=1, batch_size=20,
            random_generator=np.random.default_rng(2))
        return network.parameters

    def split(all_parameters):
        return AdamW([ParameterGroup([p for p in all_parameters if p.name == "weights"]),
                      ParameterGroup([p for p in all_parameters if p.name == "bias"], weight_decay=0.0)],
                     weight_decay=0.5)

    grouped = network_and_groups(split)
    adam = network_and_groups(Adam)
    adamw = network_and_groups(lambda p: AdamW(p, weight_decay=0.5))
    for actual, without, with_decay in zip(grouped, adam, adamw):
        expected, other = (without, with_decay) if actual.name == "bias" else (with_decay, without)
        np.testing.assert_allclose(actual.value, expected.value, rtol=1e-14)
        assert np.all(actual.value != other.value)
