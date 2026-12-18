"""Tests of src/mlkit/losses.py.

Sections:
    1. Gradients against finite differences, and the averaging convention.
    2. Values and gradients computed by hand.
    3. Values and gradients against naive per-element Python loops.
    4. Mathematical properties and relations between the losses.
    5. Losses combined with output activations (sigmoid + BCE, softmax + CCE, ...).
    6. Numerical stability: clipping, precision, huge values, NaN and infinity.
    7. Validation of arguments and the general contract.

Every test case is built by a *case generator* that returns valid targets and
predictions kept away from kinks (zero residual for MAE, |r| = delta for
Huber, margin 0 for hinge losses, ties between classes) and from the
probability clipping bounds, where finite differences legitimately disagree
with the analytic (sub-)gradient.
"""

import math

import numpy as np
import pytest

from gradcheck import check_loss_gradient, numerical_gradient, relative_error
from mlkit.losses import (
    MAE, MSE, PROBABILITY_CLIP, BinaryCrossentropy, BinaryHinge, CategoricalCrossentropy,
    CategoricalHinge, Huber, Loss, SparseCategoricalCrossentropy,
)
from mlkit.neural_network.activations import Linear, Sigmoid, Softmax

GRADIENT_TOLERANCE = 1e-7
SEEDS = [0, 1, 2]
SHAPES = [(1, 1), (4, 1), (5, 3), (16, 4)]


# =============================================================================
# Case generators: valid (y_true, y_pred) pairs away from kinks and clip bounds
# =============================================================================
def regression_case(rng, shape, delta=1.0):
    """Residuals of magnitude in [0.1, 3 max(1, delta)], never within 0.05 of delta."""
    y_true = rng.normal(size=shape)
    magnitude = rng.uniform(0.1, 3.0 * max(1.0, delta), size=shape)
    magnitude = np.where(np.abs(magnitude - delta) < 0.05, magnitude + 0.1, magnitude)
    return y_true, y_true + rng.choice([-1.0, 1.0], size=shape) * magnitude


def binary_probability_case(rng, shape):
    """Soft and hard labels mixed; probabilities in [0.05, 0.95]."""
    y_true = np.where(rng.random(shape) < 0.5, rng.integers(0, 2, size=shape), rng.random(shape))
    return y_true.astype(float), rng.uniform(0.05, 0.95, size=shape)


def softmax_rows(rng, shape):
    """Probability rows with every p >= 0.2 / K.

    Finite differences of -ln p have truncation error eps^2 / (3 p^2) relative
    to the derivative, so probabilities near 0 would make a correct gradient
    look wrong; mixing with the uniform distribution keeps them away from 0.
    """
    logits = rng.normal(size=shape)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return 0.8 * exp / exp.sum(axis=1, keepdims=True) + 0.2 / shape[1]


def one_hot(labels, n_classes):
    return np.eye(n_classes)[labels]


def categorical_probability_case(rng, shape):
    """Half the rows one-hot, half soft (Dirichlet) targets."""
    n_samples, n_classes = shape
    y_true = rng.dirichlet(np.ones(n_classes), size=n_samples)
    hard = rng.random(n_samples) < 0.5
    y_true[hard] = one_hot(rng.integers(0, n_classes, size=hard.sum()), n_classes)
    return y_true, softmax_rows(rng, shape)


def sparse_case(rng, shape):
    return rng.integers(0, shape[1], size=shape[0]), softmax_rows(rng, shape)


def binary_hinge_case(rng, shape):
    """Labels in {-1, 1}; margins 1 - y s kept at least 0.1 away from 0."""
    y_true = rng.choice([-1.0, 1.0], size=shape)
    scores = rng.normal(scale=2.0, size=shape)
    near_kink = np.abs(1.0 - y_true * scores) < 0.1
    return y_true, np.where(near_kink, scores + 0.5 * y_true, scores)


def categorical_hinge_case(rng, shape):
    """One-hot labels; every margin and the gap to the second hardest class >= 0.1."""
    n_samples, n_classes = shape
    labels = rng.integers(0, n_classes, size=n_samples)
    scores = np.empty(shape)
    for row in range(n_samples):
        while True:
            candidate = rng.normal(scale=2.0, size=n_classes)
            others = np.sort(np.delete(candidate, labels[row]))
            margin = 1.0 + others[-1] - candidate[labels[row]]
            gap = others[-1] - others[-2] if n_classes > 2 else 1.0
            if abs(margin) >= 0.1 and gap >= 0.1:
                scores[row] = candidate
                break
    return one_hot(labels, n_classes), scores


LOSSES = {   # name: (factory, case generator, minimum number of classes for gradient checks)
    "mse": (MSE, regression_case, 1),
    "mae": (MAE, regression_case, 1),
    "huber": (Huber, regression_case, 1),
    "huber_0.3": (lambda: Huber(0.3), lambda rng, shape: regression_case(rng, shape, 0.3), 1),
    "huber_5": (lambda: Huber(5.0), lambda rng, shape: regression_case(rng, shape, 5.0), 1),
    "bce": (BinaryCrossentropy, binary_probability_case, 1),
    "cce": (CategoricalCrossentropy, categorical_probability_case, 2),   # K = 1: p = 1 is the clip bound
    "sparse_cce": (SparseCategoricalCrossentropy, sparse_case, 2),
    "binary_hinge": (BinaryHinge, binary_hinge_case, 1),
    "categorical_hinge": (CategoricalHinge, categorical_hinge_case, 2),
}
ALL = [pytest.param(name, id=name) for name in LOSSES]
ELEMENT_WISE = ["mse", "mae", "huber", "huber_0.3", "huber_5", "bce", "binary_hinge"]
CATEGORICAL = ["cce", "sparse_cce", "categorical_hinge"]


def make_case(name, seed=0, shape=(6, 3)):
    factory, generator, _ = LOSSES[name]
    return factory(), *generator(np.random.default_rng(seed), shape)


def averaging_count(name, y_pred):
    """The n that the loss divides by: all elements, or the number of rows."""
    return y_pred.shape[0] if name in CATEGORICAL else y_pred.size


def stack_twice(array):
    return np.concatenate([array, array], axis=0)


# =============================================================================
# 1. Gradients against finite differences, and the averaging convention
# =============================================================================
GRADIENT_CASES = [pytest.param(name, shape, id=f"{name}-{shape}")
                  for name in LOSSES for shape in SHAPES if shape[1] >= LOSSES[name][2]]


@pytest.mark.parametrize("name, shape", GRADIENT_CASES)
@pytest.mark.parametrize("seed", SEEDS)
def test_gradient_matches_finite_differences(name, shape, seed):
    loss, y_true, y_pred = make_case(name, seed, shape)
    assert check_loss_gradient(loss, y_true, y_pred) < GRADIENT_TOLERANCE


@pytest.mark.parametrize("name", ALL)
def test_gradient_matches_finite_differences_for_a_large_batch(name):
    loss, y_true, y_pred = make_case(name, 7, (64, 5))
    assert check_loss_gradient(loss, y_true, y_pred) < GRADIENT_TOLERANCE


@pytest.mark.parametrize("name", ALL)
def test_duplicating_the_batch_keeps_the_value_and_halves_the_gradient(name):
    """The loss owns the averaging: twice the data is the same mean, half the weight each."""
    loss, y_true, y_pred = make_case(name, 3)
    value, gradient = loss.value(y_true, y_pred), loss.gradient(y_true, y_pred)
    doubled_true, doubled_pred = stack_twice(y_true), stack_twice(y_pred)
    assert loss.value(doubled_true, doubled_pred) == pytest.approx(value, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(loss.gradient(doubled_true, doubled_pred),
                               stack_twice(gradient) / 2, rtol=1e-15, atol=0)


@pytest.mark.parametrize("name", ALL)
def test_permuting_the_samples_permutes_the_gradient_and_keeps_the_value(name):
    loss, y_true, y_pred = make_case(name, 4, (7, 3))
    order = np.random.default_rng(0).permutation(7)
    assert loss.value(y_true[order], y_pred[order]) == pytest.approx(
        loss.value(y_true, y_pred), rel=1e-14, abs=0.0)
    np.testing.assert_array_equal(loss.gradient(y_true[order], y_pred[order]),
                                  loss.gradient(y_true, y_pred)[order])


@pytest.mark.parametrize("name", ALL)
def test_value_is_the_mean_of_single_sample_values(name):
    """Categorical losses: mean over rows. Element-wise losses: mean over elements."""
    loss, y_true, y_pred = make_case(name, 5, (6, 3))
    if name in CATEGORICAL:
        singles = [loss.value(y_true[i:i + 1], y_pred[i:i + 1]) for i in range(6)]
    else:
        singles = [loss.value(y_true[i:i + 1, j:j + 1], y_pred[i:i + 1, j:j + 1])
                   for i in range(6) for j in range(3)]
    assert loss.value(y_true, y_pred) == pytest.approx(np.mean(singles), rel=1e-13, abs=0.0)


@pytest.mark.parametrize("name", ALL)
def test_gradient_is_single_sample_gradient_divided_by_the_count(name):
    loss, y_true, y_pred = make_case(name, 6, (5, 3))
    gradient = loss.gradient(y_true, y_pred)
    n = averaging_count(name, y_pred)
    for i in range(5):
        single = loss.gradient(y_true[i:i + 1], y_pred[i:i + 1])
        single_count = averaging_count(name, y_pred[i:i + 1])
        np.testing.assert_allclose(gradient[i:i + 1] * n, single * single_count, rtol=1e-14, atol=0)


# =============================================================================
# 2. Values and gradients computed by hand
# =============================================================================
REGRESSION_TRUE = [[1.0, 2.0], [3.0, 4.0]]
REGRESSION_PRED = [[1.0, 1.0], [1.0, 1.0]]   # residuals p - y: 0, -1, -2, -3

HAND_CASES = [
    pytest.param(MSE(), REGRESSION_TRUE, REGRESSION_PRED, (0 + 1 + 4 + 9) / 4,
                 [[0.0, -0.5], [-1.0, -1.5]], id="mse"),
    pytest.param(MAE(), REGRESSION_TRUE, REGRESSION_PRED, (0 + 1 + 2 + 3) / 4,
                 [[0.0, -0.25], [-0.25, -0.25]], id="mae"),
    # h(0)=0, h(-1)=1/2 (quadratic piece, |r| = delta), h(-2)=2-1/2, h(-3)=3-1/2
    pytest.param(Huber(), REGRESSION_TRUE, REGRESSION_PRED, (0 + 0.5 + 1.5 + 2.5) / 4,
                 [[0.0, -0.25], [-0.25, -0.25]], id="huber"),
    # delta = 2: h(-1) = 1/2, h(-2) = 2 (both pieces give 2), h(-3) = 2 (3 - 1) = 4
    pytest.param(Huber(2.0), REGRESSION_TRUE, REGRESSION_PRED, (0 + 0.5 + 2.0 + 4.0) / 4,
                 [[0.0, -0.25], [-0.5, -0.5]], id="huber_2"),
    # -(ln 0.8 + ln 0.75) / 2; gradient (p - y) / (p (1 - p)) / 2
    pytest.param(BinaryCrossentropy(), [[1.0, 0.0]], [[0.8, 0.25]],
                 -(math.log(0.8) + math.log(0.75)) / 2, [[-0.625, 2.0 / 3.0]], id="bce"),
    # soft label 0.5 at p = 0.5: ln 2, gradient 0
    pytest.param(BinaryCrossentropy(), [[0.5]], [[0.5]], math.log(2.0), [[0.0]], id="bce_soft"),
    pytest.param(CategoricalCrossentropy(), [[0, 1, 0], [1, 0, 0]],
                 [[0.2, 0.5, 0.3], [0.25, 0.25, 0.5]], 1.5 * math.log(2.0),
                 [[0.0, -1.0, 0.0], [-2.0, 0.0, 0.0]], id="cce"),
    # soft target (0.5, 0.5) against (0.5, 0.5): ln 2; gradient -y / (N p) = -1
    pytest.param(CategoricalCrossentropy(), [[0.5, 0.5]], [[0.5, 0.5]], math.log(2.0),
                 [[-1.0, -1.0]], id="cce_soft"),
    pytest.param(SparseCategoricalCrossentropy(), [1, 0],
                 [[0.2, 0.5, 0.3], [0.25, 0.25, 0.5]], 1.5 * math.log(2.0),
                 [[0.0, -1.0, 0.0], [-2.0, 0.0, 0.0]], id="sparse_cce"),
    # margins 1 - y s: -1 (ok), 1.5, 0.75
    pytest.param(BinaryHinge(), [[1.0], [-1.0], [1.0]], [[2.0], [0.5], [0.25]],
                 (0 + 1.5 + 0.75) / 3, [[0.0], [1 / 3], [-1 / 3]], id="binary_hinge"),
    pytest.param(BinaryHinge(), [[1.0], [0.0], [1.0]], [[2.0], [0.5], [0.25]],
                 (0 + 1.5 + 0.75) / 3, [[0.0], [1 / 3], [-1 / 3]], id="binary_hinge_01"),
    # row 1: 1 + 1.5 - 2 = 0.5 (hardest other: class 1); row 2: 1 + 3 - 2.5 = 1.5
    pytest.param(CategoricalHinge(), [[1, 0, 0], [0, 0, 1]], [[2.0, 1.5, 0.0], [1.0, 3.0, 2.5]],
                 1.0, [[-0.5, 0.5, 0.0], [0.0, 0.5, -0.5]], id="categorical_hinge"),
]


@pytest.mark.parametrize("loss, y_true, y_pred, value, gradient", HAND_CASES)
def test_hand_computed_values(loss, y_true, y_pred, value, gradient):
    assert loss.value(y_true, y_pred) == pytest.approx(value, rel=1e-14, abs=1e-15)


@pytest.mark.parametrize("loss, y_true, y_pred, value, gradient", HAND_CASES)
def test_hand_computed_gradients(loss, y_true, y_pred, value, gradient):
    np.testing.assert_allclose(loss.gradient(y_true, y_pred), gradient, rtol=1e-14, atol=1e-15)


# =============================================================================
# 3. Against naive per-element Python loops
# =============================================================================
def naive(name, y_true, y_pred):
    """Value and gradient written as plain loops with the math module."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    n_rows, n_cols = y_pred.shape
    gradient = np.zeros((n_rows, n_cols))
    total = 0.0
    clip = lambda p: min(max(p, PROBABILITY_CLIP), 1 - PROBABILITY_CLIP)
    delta = {"huber": 1.0, "huber_0.3": 0.3, "huber_5": 5.0}.get(name)
    if name in ELEMENT_WISE:
        count = n_rows * n_cols
        for i in range(n_rows):
            for j in range(n_cols):
                y, p = y_true[i, j], y_pred[i, j]
                r = p - y
                if name == "mse":
                    total += r * r; gradient[i, j] = 2 * r
                elif name == "mae":
                    total += abs(r); gradient[i, j] = float(r > 0) - float(r < 0)
                elif delta is not None:
                    if abs(r) <= delta:
                        total += r * r / 2; gradient[i, j] = r
                    else:
                        total += delta * (abs(r) - delta / 2); gradient[i, j] = math.copysign(delta, r)
                elif name == "bce":
                    q = clip(p)
                    total -= y * math.log(q) + (1 - y) * math.log(1 - q)
                    gradient[i, j] = -y / q + (1 - y) / (1 - q)
                elif name == "binary_hinge":
                    total += max(0.0, 1 - y * p); gradient[i, j] = -y if 1 - y * p > 0 else 0.0
    else:
        count = n_rows
        for i in range(n_rows):
            if name == "cce":
                for j in range(n_cols):
                    total -= y_true[i, j] * math.log(clip(y_pred[i, j]))
                    gradient[i, j] = -y_true[i, j] / clip(y_pred[i, j])
            elif name == "sparse_cce":
                c = int(y_true[i])
                total -= math.log(clip(y_pred[i, c])); gradient[i, c] = -1 / clip(y_pred[i, c])
            elif name == "categorical_hinge":
                t = int(np.argmax(y_true[i]))
                others = [j for j in range(n_cols) if j != t]
                hardest = max(others, key=lambda j: y_pred[i, j])
                margin = 1 + y_pred[i, hardest] - y_pred[i, t]
                if margin > 0:
                    total += margin; gradient[i, hardest] += 1; gradient[i, t] -= 1
    return total / count, gradient / count


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("seed", SEEDS)
def test_matches_naive_loop_implementation(name, seed):
    loss, y_true, y_pred = make_case(name, seed, (9, 4))
    expected_value, expected_gradient = naive(name, y_true, y_pred)
    assert loss.value(y_true, y_pred) == pytest.approx(expected_value, rel=1e-13, abs=0.0)
    np.testing.assert_allclose(loss.gradient(y_true, y_pred), expected_gradient, rtol=1e-13, atol=0)


# =============================================================================
# 4. Mathematical properties and relations between the losses
# =============================================================================
@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("seed", SEEDS)
def test_values_are_non_negative(name, seed):
    loss, y_true, y_pred = make_case(name, seed, (10, 3))
    assert loss.value(y_true, y_pred) >= 0.0


@pytest.mark.parametrize("loss", [MSE(), MAE(), Huber(), Huber(0.01)], ids=["mse", "mae", "huber", "huber_small"])
def test_regression_losses_are_zero_with_zero_gradient_at_a_perfect_prediction(loss):
    y = np.random.default_rng(0).normal(size=(5, 2))
    assert loss.value(y, y) == 0.0
    np.testing.assert_array_equal(loss.gradient(y, y), np.zeros((5, 2)))


@pytest.mark.parametrize("loss", [MSE(), MAE(), Huber(0.7)], ids=["mse", "mae", "huber"])
def test_regression_losses_are_symmetric_in_their_arguments(loss):
    y_true, y_pred = regression_case(np.random.default_rng(1), (6, 2), 0.7)
    assert loss.value(y_true, y_pred) == loss.value(y_pred, y_true)
    np.testing.assert_array_equal(loss.gradient(y_pred, y_true), -loss.gradient(y_true, y_pred))


def test_mse_is_minimized_by_the_mean_and_mae_by_the_median():
    targets = np.array([[0.0], [1.0], [2.0], [10.0], [3.0]])   # mean 3.2, median 2
    assert np.sum(MSE().gradient(targets, np.full((5, 1), 3.2))) == pytest.approx(0.0, abs=1e-15)
    assert np.sum(MAE().gradient(targets, np.full((5, 1), 2.0))) == 0.0
    for constant in [1.9, 2.1, 3.0]:   # any other constant has a larger MAE
        assert MAE().value(targets, np.full((5, 1), constant)) > MAE().value(targets, np.full((5, 1), 2.0))


def test_mae_gradient_magnitude_is_exactly_one_over_m_away_from_zero_residual():
    loss, y_true, y_pred = make_case("mae", 0, (4, 5))
    np.testing.assert_array_equal(np.abs(loss.gradient(y_true, y_pred)), np.full((4, 5), 1 / 20))


def test_huber_is_half_mse_for_small_residuals():
    rng = np.random.default_rng(2)
    y_true = rng.normal(size=(8, 3))
    y_pred = y_true + rng.uniform(-0.9, 0.9, size=(8, 3))
    assert Huber(1.0).value(y_true, y_pred) == pytest.approx(MSE().value(y_true, y_pred) / 2, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(Huber(1.0).gradient(y_true, y_pred), MSE().gradient(y_true, y_pred) / 2, rtol=1e-14)


def test_huber_is_shifted_scaled_mae_for_large_residuals():
    delta = 0.5
    rng = np.random.default_rng(3)
    y_true = rng.normal(size=(8, 3))
    y_pred = y_true + rng.choice([-1, 1], size=(8, 3)) * rng.uniform(0.6, 5.0, size=(8, 3))
    expected = delta * MAE().value(y_true, y_pred) - delta ** 2 / 2
    assert Huber(delta).value(y_true, y_pred) == pytest.approx(expected, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(Huber(delta).gradient(y_true, y_pred),
                               delta * MAE().gradient(y_true, y_pred), rtol=1e-15)


@pytest.mark.parametrize("delta", [0.1, 1.0, 3.0])
def test_huber_is_bounded_by_half_mse_and_has_bounded_gradient(delta):
    loss, y_true, y_pred = make_case("huber", 4, (20, 3))
    assert Huber(delta).value(y_true, y_pred) <= MSE().value(y_true, y_pred) / 2
    assert np.max(np.abs(Huber(delta).gradient(y_true, y_pred))) <= delta / 60 * (1 + 1e-15)


@pytest.mark.parametrize("delta", [0.3, 1.0, 2.5])
def test_huber_value_and_slope_are_continuous_at_the_threshold(delta):
    """Both pieces meet at |r| = delta with value delta^2/2 and slope delta."""
    for sign in [-1.0, 1.0]:
        below, at, above = (Huber(delta).value([[0.0]], [[sign * r]])
                            for r in (np.nextafter(delta, 0), delta, np.nextafter(delta, 10)))
        assert at == delta ** 2 / 2
        assert below == pytest.approx(at, rel=1e-15, abs=0.0) and above == pytest.approx(at, rel=1e-15, abs=0.0)
        assert Huber(delta).gradient([[0.0]], [[sign * delta]])[0, 0] == sign * delta


def test_huber_with_a_huge_delta_is_half_mse():
    loss, y_true, y_pred = make_case("mse", 5, (6, 2))
    assert Huber(1e6).value(y_true, y_pred) == pytest.approx(MSE().value(y_true, y_pred) / 2, rel=1e-14, abs=0.0)


def test_binary_crossentropy_is_minimized_at_p_equal_y_with_value_the_entropy():
    y = np.array([[0.1, 0.3, 0.5, 0.8, 0.95]])
    entropy = -(y * np.log(y) + (1 - y) * np.log(1 - y))
    assert BinaryCrossentropy().value(y, y) == pytest.approx(entropy.mean(), rel=1e-14, abs=0.0)
    np.testing.assert_array_equal(BinaryCrossentropy().gradient(y, y), np.zeros_like(y))
    for shift in [-0.02, 0.02]:
        assert BinaryCrossentropy().value(y, y + shift) > BinaryCrossentropy().value(y, y)


def test_binary_crossentropy_is_two_class_categorical_crossentropy():
    y_true, y_pred = binary_probability_case(np.random.default_rng(6), (12, 1))
    two_class_true = np.hstack([1 - y_true, y_true])
    two_class_pred = np.hstack([1 - y_pred, y_pred])
    assert BinaryCrossentropy().value(y_true, y_pred) == pytest.approx(
        CategoricalCrossentropy().value(two_class_true, two_class_pred), rel=1e-14, abs=0.0)


def test_binary_crossentropy_over_columns_is_the_mean_of_per_column_losses():
    y_true, y_pred = binary_probability_case(np.random.default_rng(7), (10, 4))
    per_column = [BinaryCrossentropy().value(y_true[:, [j]], y_pred[:, [j]]) for j in range(4)]
    assert BinaryCrossentropy().value(y_true, y_pred) == pytest.approx(np.mean(per_column), rel=1e-14, abs=0.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_sparse_equals_categorical_crossentropy_with_one_hot_labels(seed):
    labels, y_pred = sparse_case(np.random.default_rng(seed), (11, 5))
    targets = one_hot(labels, 5)
    sparse, dense = SparseCategoricalCrossentropy(), CategoricalCrossentropy()
    assert sparse.value(labels, y_pred) == pytest.approx(dense.value(targets, y_pred), rel=1e-15, abs=0.0)
    np.testing.assert_array_equal(sparse.gradient(labels, y_pred), dense.gradient(targets, y_pred))


def test_sparse_labels_can_be_any_integer_type_or_whole_floats():
    labels, y_pred = sparse_case(np.random.default_rng(8), (6, 4))
    reference = SparseCategoricalCrossentropy().gradient(labels, y_pred)
    for converted in [labels.astype(np.int8), labels.astype(np.uint64), labels.astype(float), labels.tolist()]:
        np.testing.assert_array_equal(SparseCategoricalCrossentropy().gradient(converted, y_pred), reference)


def test_categorical_crossentropy_of_one_hot_target_is_minus_log_of_true_probability():
    y_pred = np.array([[0.1, 0.7, 0.2]])
    assert CategoricalCrossentropy().value([[0, 1, 0]], y_pred) == pytest.approx(-math.log(0.7), rel=1e-15, abs=0.0)


def test_categorical_crossentropy_with_one_class_is_minus_log_p():
    assert CategoricalCrossentropy().value([[1.0], [1.0]], [[0.5], [0.25]]) == pytest.approx(
        (math.log(2) + math.log(4)) / 2, rel=1e-15, abs=0.0)


def test_binary_hinge_labels_zero_and_minus_one_are_equivalent():
    loss, y_true, y_pred = make_case("binary_hinge", 9, (8, 2))
    zero_one = np.where(y_true == -1, 0.0, y_true)
    assert loss.value(zero_one, y_pred) == loss.value(y_true, y_pred)
    np.testing.assert_array_equal(loss.gradient(zero_one, y_pred), loss.gradient(y_true, y_pred))


def test_hinge_losses_are_zero_when_every_margin_is_at_least_one():
    assert BinaryHinge().value([[1.0], [-1.0]], [[1.0], [-3.0]]) == 0.0
    np.testing.assert_array_equal(BinaryHinge().gradient([[1.0], [-1.0]], [[1.0], [-3.0]]), [[0.0], [0.0]])
    assert CategoricalHinge().value([[0, 1, 0]], [[0.0, 2.0, 1.0]]) == 0.0   # margin exactly 0
    np.testing.assert_array_equal(CategoricalHinge().gradient([[0, 1, 0]], [[0.0, 2.0, 1.0]]), [[0.0, 0.0, 0.0]])


@pytest.mark.parametrize("seed", SEEDS)
def test_two_class_categorical_hinge_is_binary_hinge_on_the_score_difference(seed):
    """With s_1 - s_0 = d and y = +1 for class 1: 1 + s_other - s_true = 1 - y d."""
    targets, scores = categorical_hinge_case(np.random.default_rng(seed), (10, 2))
    y = np.where(targets[:, 1] == 1, 1.0, -1.0)[:, None]
    difference = (scores[:, 1] - scores[:, 0])[:, None]
    assert CategoricalHinge().value(targets, scores) == pytest.approx(
        BinaryHinge().value(y, difference), rel=1e-14, abs=0.0)
    binary_gradient = BinaryHinge().gradient(y, difference)[:, 0]
    categorical_gradient = CategoricalHinge().gradient(targets, scores)
    np.testing.assert_allclose(categorical_gradient[:, 1], binary_gradient, rtol=1e-15)
    np.testing.assert_allclose(categorical_gradient[:, 0], -binary_gradient, rtol=1e-15)


@pytest.mark.parametrize("seed", SEEDS)
def test_categorical_hinge_gradient_moves_only_two_scores_per_violated_row(seed):
    loss, y_true, y_pred = make_case("categorical_hinge", seed, (12, 5))
    gradient = loss.gradient(y_true, y_pred)
    np.testing.assert_allclose(gradient.sum(axis=1), 0.0, atol=1e-17)
    nonzero = np.count_nonzero(gradient, axis=1)
    assert set(nonzero) <= {0, 2}
    assert np.all(gradient[y_true == 1] <= 0)   # the true score is only ever pushed up


def test_categorical_hinge_is_invariant_to_adding_a_constant_to_a_row():
    loss, y_true, y_pred = make_case("categorical_hinge", 3, (6, 4))
    shifted = y_pred + np.arange(6)[:, None] * 0.5
    assert loss.value(y_true, shifted) == pytest.approx(loss.value(y_true, y_pred), rel=1e-14, abs=0.0)
    np.testing.assert_array_equal(loss.gradient(y_true, shifted), loss.gradient(y_true, y_pred))


def test_categorical_hinge_ties_go_to_the_lowest_index():
    gradient = CategoricalHinge().gradient([[0, 0, 1]], [[1.0, 1.0, 0.0]])
    np.testing.assert_array_equal(gradient, [[1.0, 0.0, -1.0]])


@pytest.mark.parametrize("name", ALL)
def test_a_small_step_against_the_gradient_decreases_the_loss(name):
    loss, y_true, y_pred = make_case(name, 11, (8, 3))
    step = -1e-4 * loss.gradient(y_true, y_pred) / np.max(np.abs(loss.gradient(y_true, y_pred)))
    assert loss.value(y_true, y_pred + step) < loss.value(y_true, y_pred)


# =============================================================================
# 5. Losses combined with output activations
# =============================================================================
def backprop(activation, loss, y_true, logits):
    """Gradient of loss(y_true, activation(logits)) with respect to the logits."""
    probabilities = activation.forward(logits)
    return probabilities, activation.backward(loss.gradient(y_true, probabilities))


@pytest.mark.parametrize("seed", SEEDS)
def test_sigmoid_followed_by_binary_crossentropy_gives_p_minus_y_over_m(seed):
    rng = np.random.default_rng(seed)
    logits = rng.uniform(-5, 5, size=(7, 3))
    y_true = rng.integers(0, 2, size=(7, 3)).astype(float)
    p, gradient = backprop(Sigmoid(), BinaryCrossentropy(), y_true, logits)
    np.testing.assert_allclose(gradient, (p - y_true) / 21, rtol=1e-12, atol=1e-17)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("soft", [False, True], ids=["one_hot", "soft"])
def test_softmax_followed_by_categorical_crossentropy_gives_p_minus_y_over_n(seed, soft):
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=2.0, size=(6, 4))
    y_true = rng.dirichlet(np.ones(4), size=6) if soft else one_hot(rng.integers(0, 4, size=6), 4)
    p, gradient = backprop(Softmax(), CategoricalCrossentropy(), y_true, logits)
    np.testing.assert_allclose(gradient, (p - y_true) / 6, rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize("seed", SEEDS)
def test_softmax_followed_by_sparse_crossentropy_gives_p_minus_one_hot_over_n(seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=2.0, size=(6, 4))
    labels = rng.integers(0, 4, size=6)
    p, gradient = backprop(Softmax(), SparseCategoricalCrossentropy(), labels, logits)
    np.testing.assert_allclose(gradient, (p - one_hot(labels, 4)) / 6, rtol=1e-12, atol=1e-16)


def test_linear_followed_by_mse_gives_two_residuals_over_m():
    rng = np.random.default_rng(0)
    y_true, outputs = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    _, gradient = backprop(Linear(), MSE(), y_true, outputs)
    np.testing.assert_array_equal(gradient, 2 * (outputs - y_true) / 10)


@pytest.mark.parametrize("activation, loss, targets", [
    pytest.param(Sigmoid, BinaryCrossentropy, lambda rng: rng.integers(0, 2, (5, 3)).astype(float), id="sigmoid_bce"),
    pytest.param(Softmax, CategoricalCrossentropy, lambda rng: one_hot(rng.integers(0, 3, 5), 3), id="softmax_cce"),
    pytest.param(Softmax, SparseCategoricalCrossentropy, lambda rng: rng.integers(0, 3, 5), id="softmax_sparse"),
    pytest.param(Linear, Huber, lambda rng: rng.normal(size=(5, 3)) * 3, id="linear_huber"),
])
def test_composed_gradient_with_respect_to_logits_matches_finite_differences(activation, loss, targets):
    rng = np.random.default_rng(12)
    logits, y_true = rng.normal(size=(5, 3)), targets(rng)
    _, gradient = backprop(activation(), loss(), y_true, logits)
    numerical = numerical_gradient(lambda z: loss().value(y_true, activation().forward(z)), logits)
    assert relative_error(gradient, numerical) < GRADIENT_TOLERANCE


# =============================================================================
# 6. Numerical stability
# =============================================================================
@pytest.mark.parametrize("name", ["bce", "cce", "sparse_cce"])
def test_probabilities_exactly_zero_and_one_give_finite_values_and_gradients(name):
    with np.errstate(all="raise"):
        if name == "bce":
            loss, y_true, y_pred = BinaryCrossentropy(), [[1.0, 0.0, 1.0, 0.0]], [[0.0, 1.0, 1.0, 0.0]]
        elif name == "cce":
            loss, y_true, y_pred = CategoricalCrossentropy(), [[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]
        else:
            loss, y_true, y_pred = SparseCategoricalCrossentropy(), [0, 1], [[0.0, 1.0], [0.0, 1.0]]
        value, gradient = loss.value(y_true, y_pred), loss.gradient(y_true, y_pred)
    assert np.isfinite(value) and np.all(np.isfinite(gradient))


def test_a_completely_wrong_prediction_costs_minus_log_of_the_clip_bound():
    assert BinaryCrossentropy().value([[1.0]], [[0.0]]) == pytest.approx(-math.log(PROBABILITY_CLIP), rel=1e-15, abs=0.0)
    assert BinaryCrossentropy().value([[0.0]], [[1.0]]) == pytest.approx(-math.log1p(-(1 - PROBABILITY_CLIP)), rel=1e-12, abs=0.0)
    assert SparseCategoricalCrossentropy().value([0], [[0.0, 1.0]]) == pytest.approx(-math.log(PROBABILITY_CLIP), rel=1e-15, abs=0.0)


def test_a_correct_hard_prediction_costs_almost_nothing():
    assert 0.0 < BinaryCrossentropy().value([[1.0, 0.0]], [[1.0, 0.0]]) < 1.1e-12
    assert 0.0 < CategoricalCrossentropy().value([[0.0, 1.0]], [[0.0, 1.0]]) < 1.1e-12


def test_gradient_at_clipped_probabilities_is_the_formula_at_the_clip_bound():
    """Not the derivative of the clipping (0), so a saturated sigmoid still learns."""
    gradient = BinaryCrossentropy().gradient([[1.0]], [[0.0]])[0, 0]
    expected = (PROBABILITY_CLIP - 1.0) / (PROBABILITY_CLIP * (1.0 - PROBABILITY_CLIP))
    assert gradient == pytest.approx(expected, rel=1e-15, abs=0.0) and gradient < -1e11
    assert SparseCategoricalCrossentropy().gradient([1], [[1.0, 0.0]])[0, 1] == pytest.approx(
        -1 / PROBABILITY_CLIP, rel=1e-15, abs=0.0)


@pytest.mark.parametrize("p", [1e-10, 1e-7, 1e-4])
def test_binary_crossentropy_keeps_relative_precision_for_small_probabilities(p):
    """ln(1 - p) via log1p: log(1 - p) would lose about |log10 p| digits."""
    assert BinaryCrossentropy().value([[0.0]], [[p]]) == pytest.approx(-math.log1p(-p), rel=1e-15, abs=0.0)


@pytest.mark.parametrize("loss", [MAE(), Huber(), Huber(1e-3)], ids=["mae", "huber", "huber_small"])
def test_robust_losses_handle_huge_residuals_without_overflow(loss):
    with np.errstate(all="raise"):
        value = loss.value([[0.0, 0.0]], [[1e300, -1e300]])
        gradient = loss.gradient([[0.0, 0.0]], [[1e300, -1e300]])
    assert np.isfinite(value) and value > 1e290
    assert np.all(np.isfinite(gradient))


def test_huber_large_residual_value_is_exact():
    assert Huber(2.0).value([[0.0]], [[1e300]]) == 2.0 * (1e300 - 1.0)


def test_mse_overflows_only_where_the_true_value_exceeds_float64():
    with np.errstate(all="raise"):
        assert MSE().value([[0.0]], [[1e150]]) == pytest.approx(1e300, rel=1e-15, abs=0.0)
    with pytest.warns(RuntimeWarning, match="overflow"):
        assert MSE().value([[0.0]], [[1e200]]) == np.inf


@pytest.mark.parametrize("loss", [BinaryHinge(), CategoricalHinge()], ids=["binary", "categorical"])
def test_hinge_losses_handle_huge_scores(loss):
    y_true = [[1.0, 0.0]] if isinstance(loss, CategoricalHinge) else [[1.0, -1.0]]
    with np.errstate(all="raise"):
        value = loss.value(y_true, [[-1e300, 1e300]])
        gradient = loss.gradient(y_true, [[-1e300, 1e300]])
    assert np.isfinite(value) and np.all(np.isfinite(gradient))


@pytest.mark.parametrize("name", ELEMENT_WISE)
def test_nan_prediction_propagates_silently_to_the_value_and_its_own_gradient_element(name):
    loss, y_true, y_pred = make_case(name, 0, (4, 3))
    y_pred = y_pred.copy()
    y_pred[1, 2] = np.nan
    assert math.isnan(loss.value(y_true, y_pred))
    gradient = loss.gradient(y_true, y_pred)
    expected_nan = np.zeros((4, 3), bool)
    expected_nan[1, 2] = True
    np.testing.assert_array_equal(np.isnan(gradient), expected_nan)


@pytest.mark.parametrize("name", CATEGORICAL)
def test_nan_prediction_propagates_silently_and_stays_in_its_row(name):
    loss, y_true, y_pred = make_case(name, 1, (4, 3))
    y_pred = y_pred.copy()
    y_pred[2, 0] = np.nan
    assert math.isnan(loss.value(y_true, y_pred))
    gradient = loss.gradient(y_true, y_pred)
    assert np.isnan(gradient[2, 0])
    assert not np.any(np.isnan(np.delete(gradient, 2, axis=0)))
    clean = loss.gradient(np.delete(np.asarray(y_true), 2, axis=0), np.delete(y_pred, 2, axis=0))
    np.testing.assert_allclose(np.delete(gradient, 2, axis=0) * 4, clean * 3, rtol=1e-15)


@pytest.mark.parametrize("name", ["mse", "mae", "huber", "bce"])
def test_nan_target_propagates_silently(name):
    loss, y_true, y_pred = make_case(name, 2, (3, 2))
    y_true = y_true.copy()
    y_true[0, 1] = np.nan
    assert math.isnan(loss.value(y_true, y_pred))
    assert np.isnan(loss.gradient(y_true, y_pred)[0, 1])


def test_infinite_regression_inputs_give_inf_or_nan_silently():
    assert MSE().value([[0.0]], [[np.inf]]) == np.inf
    assert MAE().value([[0.0]], [[-np.inf]]) == np.inf
    assert Huber().value([[0.0]], [[np.inf]]) == np.inf
    np.testing.assert_array_equal(Huber().gradient([[0.0]], [[np.inf]]), [[1.0]])
    assert math.isnan(MSE().value([[np.inf]], [[np.inf]]))   # inf - inf, no RuntimeWarning
    assert math.isnan(MAE().value([[-np.inf]], [[-np.inf]]))


def test_categorical_hinge_with_infinite_scores():
    loss = CategoricalHinge()
    assert loss.value([[1, 0]], [[0.0, np.inf]]) == np.inf            # hopeless: other class wins by inf
    assert loss.value([[1, 0]], [[np.inf, 5.0]]) == 0.0               # true class wins by inf
    assert loss.value([[1, 0, 0]], [[0.0, -np.inf, -np.inf]]) == 0.0  # every other class is masked
    np.testing.assert_array_equal(loss.gradient([[1, 0, 0]], [[0.0, -np.inf, -np.inf]]), [[0.0, 0.0, 0.0]])
    assert math.isnan(loss.value([[1, 0]], [[np.inf, np.inf]]))       # inf - inf, silently
    assert loss.value([[1, 0], [0, 1]], [[np.inf, np.inf], [0.0, 2.0]]) != loss.value([[0, 1]], [[0.0, 2.0]])


def test_categorical_hinge_infinite_score_in_an_unrelated_class_does_not_poison_the_true_score():
    """Reading s_t as sum(y * s) would give 0 * inf = NaN here."""
    assert CategoricalHinge().value([[1, 0, 0]], [[3.0, 1.0, -np.inf]]) == 0.0
    assert CategoricalHinge().value([[1, 0, 0]], [[0.5, 1.0, -np.inf]]) == 1.5


# =============================================================================
# 7. Validation and the general contract
# =============================================================================
@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("bad_shape", [(), (3,), (2, 3, 1), (0, 3), (3, 0)], ids=str)
def test_predictions_must_be_a_non_empty_2d_array(name, bad_shape):
    loss, y_true, _ = make_case(name)
    with pytest.raises(ValueError, match="y_pred must be a non-empty 2-D array"):
        loss.value(y_true, np.full(bad_shape, 0.5))
    with pytest.raises(ValueError, match="y_pred must be a non-empty 2-D array"):
        loss.gradient(y_true, np.full(bad_shape, 0.5))


@pytest.mark.parametrize("name", [n for n in LOSSES if n != "sparse_cce"])
@pytest.mark.parametrize("bad_shape", [(6,), (6, 1), (1, 3), (3, 6), (6, 3, 1), (12, 3), (6, 4)], ids=str)
def test_target_shape_must_equal_prediction_shape_even_if_broadcastable(name, bad_shape):
    loss, _, y_pred = make_case(name, 0, (6, 3))
    with pytest.raises(ValueError, match="does not match y_pred shape"):
        loss.value(np.zeros(bad_shape), y_pred)
    with pytest.raises(ValueError, match="does not match y_pred shape"):
        loss.gradient(np.zeros(bad_shape), y_pred)


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("bad", [[["a", "b", "c"]] * 6, [[None] * 3] * 6, np.ones((6, 3)) * 1j],
                         ids=["strings", "none", "complex"])
def test_non_real_predictions_raise_type_error(name, bad):
    loss, y_true, _ = make_case(name)
    with pytest.raises(TypeError, match="expected real numbers for y_pred"):
        loss.value(y_true, bad)
    with pytest.raises(TypeError, match="expected real numbers for y_pred"):
        loss.gradient(y_true, bad)


@pytest.mark.parametrize("name", [n for n in LOSSES if n != "sparse_cce"])
@pytest.mark.parametrize("bad", [[["1"] * 3] * 6, [[None] * 3] * 6, np.ones((6, 3)) * 1j],
                         ids=["strings", "none", "complex"])
def test_non_real_targets_raise_type_error(name, bad):
    loss, _, y_pred = make_case(name)
    with pytest.raises(TypeError, match="expected real numbers for y_true"):
        loss.value(bad, y_pred)


@pytest.mark.parametrize("loss", [BinaryCrossentropy(), CategoricalCrossentropy(), SparseCategoricalCrossentropy()],
                         ids=["bce", "cce", "sparse_cce"])
@pytest.mark.parametrize("bad_probability", [-1e-12, -0.5, 1.0 + 1e-12, 2.0, -np.inf, np.inf])
def test_crossentropies_reject_predictions_outside_zero_one(loss, bad_probability):
    y_pred = np.array([[0.5, 0.5], [0.5, 0.5]])
    y_pred[1, 0] = bad_probability
    y_true = [0, 1] if isinstance(loss, SparseCategoricalCrossentropy) else [[1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="y_pred must contain probabilities in \\[0, 1\\]"):
        loss.value(y_true, y_pred)
    with pytest.raises(ValueError, match="y_pred must contain probabilities"):
        loss.gradient(y_true, y_pred)


@pytest.mark.parametrize("bad_label", [-0.1, 1.1, 2.0, -np.inf, np.inf])
def test_binary_crossentropy_rejects_targets_outside_zero_one(bad_label):
    with pytest.raises(ValueError, match="y_true must contain probabilities"):
        BinaryCrossentropy().value([[bad_label, 0.0]], [[0.5, 0.5]])


@pytest.mark.parametrize("bad_row", [[0.5, 0.4], [0.6, 0.6], [0.0, 0.0], [1.0, 1.0], [1.0 + 2e-6, 0.0]])
def test_categorical_crossentropy_rejects_target_rows_not_summing_to_one(bad_row):
    with pytest.raises(ValueError, match="every row of y_true must sum to 1"):
        CategoricalCrossentropy().value([[1.0, 0.0], bad_row], [[0.5, 0.5], [0.5, 0.5]])


def test_categorical_crossentropy_row_sum_tolerance_accepts_rounding_errors():
    soft = np.array([[0.1, 0.2, 0.7 + 5e-7]])
    assert np.isfinite(CategoricalCrossentropy().value(soft, [[0.2, 0.3, 0.5]]))


def test_categorical_crossentropy_rejects_negative_targets_even_if_the_row_sums_to_one():
    with pytest.raises(ValueError, match="negative"):
        CategoricalCrossentropy().value([[1.5, -0.5]], [[0.5, 0.5]])


@pytest.mark.parametrize("labels, error, message", [
    ([True, False], TypeError, "labels must be integers"),
    (["0", "1"], TypeError, "labels must be integers"),
    ([None, 1], TypeError, "labels must be integers"),
    ([0.5, 1.0], ValueError, "whole numbers"),
    ([np.nan, 1.0], ValueError, "whole numbers"),
    ([np.inf, 1.0], ValueError, "whole numbers"),
    ([-1, 0], ValueError, "labels must be in \\[0, 3\\)"),
    ([0, 3], ValueError, "labels must be in \\[0, 3\\)"),
    ([0, 10 ** 12], ValueError, "labels must be in"),
    ([[0], [1]], ValueError, "labels must have shape \\(2,\\)"),
    ([0, 1, 2], ValueError, "labels must have shape \\(2,\\)"),
    ([1], ValueError, "labels must have shape"),
    (1, ValueError, "labels must have shape"),
])
def test_sparse_labels_are_validated(labels, error, message):
    y_pred = [[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]]
    with pytest.raises(error, match=message):
        SparseCategoricalCrossentropy().value(labels, y_pred)
    with pytest.raises(error, match=message):
        SparseCategoricalCrossentropy().gradient(labels, y_pred)


@pytest.mark.parametrize("labels", [[[2.0], [1.0]], [[0.5], [1.0]], [[np.nan], [1.0]], [[-2.0], [1.0]]])
def test_binary_hinge_rejects_labels_other_than_minus_one_zero_one(labels):
    with pytest.raises(ValueError, match="binary hinge labels must be in"):
        BinaryHinge().value(labels, [[0.3], [0.3]])


def test_binary_hinge_rejects_mixing_minus_one_and_zero():
    with pytest.raises(ValueError, match="mix -1 and 0"):
        BinaryHinge().gradient([[-1.0], [0.0], [1.0]], [[0.3], [0.3], [0.3]])


def test_binary_hinge_accepts_all_positive_labels():
    assert BinaryHinge().value([[1.0], [1.0]], [[0.5], [2.0]]) == 0.25


@pytest.mark.parametrize("targets", [
    [[1, 1, 0]], [[0, 0, 0]], [[0.5, 0.5, 0]], [[2, 0, 0]], [[-1, 1, 1]], [[np.nan, 1, 0]],
], ids=["two_ones", "no_one", "soft", "two", "negative", "nan"])
def test_categorical_hinge_requires_one_hot_targets(targets):
    with pytest.raises(ValueError, match="one-hot"):
        CategoricalHinge().value(targets, [[0.1, 0.2, 0.3]])


def test_categorical_hinge_requires_two_classes():
    with pytest.raises(ValueError, match="at least 2 classes"):
        CategoricalHinge().value([[1.0], [1.0]], [[0.3], [0.2]])


@pytest.mark.parametrize("delta, error", [
    (0, ValueError), (-1.0, ValueError), (float("inf"), ValueError), (float("nan"), ValueError),
    (True, TypeError), ("1.0", TypeError), (None, TypeError), ([1.0], TypeError), (1j, TypeError),
])
def test_invalid_huber_delta_is_rejected(delta, error):
    with pytest.raises(error, match="delta"):
        Huber(delta)


@pytest.mark.parametrize("delta", [1, np.int32(2), np.float32(0.5), 1e-300, 1e300])
def test_valid_huber_delta_is_stored_as_a_python_float(delta):
    loss = Huber(delta)
    assert type(loss.delta) is float and loss.delta == float(delta)


def test_huber_default_delta_is_one():
    assert Huber().delta == 1.0


@pytest.mark.parametrize("cls", [MSE, MAE, BinaryCrossentropy, CategoricalCrossentropy,
                                 SparseCategoricalCrossentropy, BinaryHinge, CategoricalHinge])
def test_losses_without_hyperparameters_reject_arguments(cls):
    with pytest.raises(TypeError):
        cls(1.0)


@pytest.mark.parametrize("name", ALL)
def test_value_is_a_python_float_and_gradient_a_new_float64_array(name):
    loss, y_true, y_pred = make_case(name)
    value, gradient = loss.value(y_true, y_pred), loss.gradient(y_true, y_pred)
    assert type(value) is float
    assert isinstance(gradient, np.ndarray) and gradient.dtype == np.float64 and gradient.shape == y_pred.shape
    assert not np.shares_memory(gradient, y_pred) and not np.shares_memory(gradient, np.asarray(y_true))


@pytest.mark.parametrize("name", ALL)
def test_arguments_are_never_modified_and_read_only_arguments_work(name):
    loss, y_true, y_pred = make_case(name)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    originals = y_true.copy(), y_pred.copy()
    y_true.flags.writeable = False
    y_pred.flags.writeable = False
    loss.value(y_true, y_pred)
    loss.gradient(y_true, y_pred)
    np.testing.assert_array_equal(y_true, originals[0])
    np.testing.assert_array_equal(y_pred, originals[1])


@pytest.mark.parametrize("name", ALL)
def test_lists_and_integer_arrays_are_accepted(name):
    loss, y_true, y_pred = make_case(name)
    assert loss.value(np.asarray(y_true).tolist(), y_pred.tolist()) == loss.value(y_true, y_pred)
    np.testing.assert_array_equal(loss.gradient(np.asarray(y_true).tolist(), y_pred.tolist()),
                                  loss.gradient(y_true, y_pred))


def test_integer_and_boolean_targets_are_converted():
    assert MSE().value(np.array([[1, 2]]), np.array([[1, 4]])) == 2.0
    assert BinaryCrossentropy().value(np.array([[True, False]]), [[0.5, 0.5]]) == pytest.approx(math.log(2), rel=1e-15, abs=0.0)


@pytest.mark.parametrize("name", ALL)
def test_non_contiguous_and_fortran_ordered_arguments_give_the_same_result(name):
    loss, y_true, y_pred = make_case(name, 0, (6, 3))
    y_true = np.asarray(y_true)
    wide_pred = np.zeros((6, 6))
    wide_pred[:, ::2] = y_pred
    fortran_pred = np.asfortranarray(y_pred)
    for variant in (wide_pred[:, ::2], fortran_pred):
        assert loss.value(y_true, variant) == pytest.approx(loss.value(y_true, y_pred), rel=1e-15, abs=0.0)
        np.testing.assert_allclose(loss.gradient(y_true, variant), loss.gradient(y_true, y_pred), rtol=1e-15)


@pytest.mark.parametrize("name", ALL)
def test_losses_are_stateless_and_deterministic(name):
    loss, y_true, y_pred = make_case(name, 1)
    first_gradient = loss.gradient(y_true, y_pred)
    other_true, other_pred = make_case(name, 2)[1:]
    loss.value(other_true, other_pred)
    loss.gradient(other_true, other_pred)
    np.testing.assert_array_equal(loss.gradient(y_true, y_pred), first_gradient)
    assert loss.value(y_true, y_pred) == make_case(name, 1)[0].value(y_true, y_pred)


@pytest.mark.parametrize("cls", [MSE, MAE, Huber, BinaryCrossentropy, CategoricalCrossentropy,
                                 SparseCategoricalCrossentropy, BinaryHinge, CategoricalHinge])
def test_every_loss_is_a_loss_subclass(cls):
    assert issubclass(cls, Loss)


def test_base_class_hooks_are_abstract():
    with pytest.raises(NotImplementedError):
        Loss().value([[1.0]], [[1.0]])
    with pytest.raises(NotImplementedError):
        Loss().gradient([[1.0]], [[1.0]])


def test_custom_loss_only_needs_the_two_hooks_and_inherits_validation():
    class SumOfDifferences(Loss):
        def _value(self, y_true, y_pred):
            return np.sum(y_pred - y_true) / y_pred.size

        def _gradient(self, y_true, y_pred):
            return np.full(y_pred.shape, 1.0 / y_pred.size)

    loss = SumOfDifferences()
    assert loss.value([[1.0, 2.0]], [[2.0, 4.0]]) == 1.5
    with pytest.raises(ValueError, match="does not match"):
        loss.value([1.0, 2.0], [[2.0, 4.0]])
    with pytest.raises(TypeError):
        loss.gradient([["a", "b"]], [[2.0, 4.0]])
