"""Tests of src/mlkit/metrics.py.

Sections:
    1. Hand-computed example (5 samples, 3 classes).
    2. Labels or scores: argmax, ties, inf, NaN, number of columns.
    3. accuracy.
    4. confusion_matrix: naive reference, properties, additivity.
    5. precision_recall: definitions, NaN without warnings.
    6. Validation shared by every metric.
    7. Arguments are never modified, outputs are new.
    8. f1_score.
    9. log_loss.
    10. roc_auc: pair counting, ties, invariance, validation.
    11. Regression metrics: MSE, RMSE, MAE, MAPE, R^2.
"""

import math

import numpy as np
import pytest

from mlkit.data import one_hot
from mlkit.losses import MAE, MSE, SparseCategoricalCrossentropy
from mlkit.metrics import (
    accuracy, confusion_matrix, f1_score, log_loss, mean_absolute_error, mean_absolute_percentage_error,
    mean_squared_error, precision_recall, r2_score, roc_auc, root_mean_squared_error,
)

Y_TRUE = [0, 1, 2, 2, 1]
Y_PRED = [0, 2, 2, 2, 1]


def rng(seed=0):
    return np.random.default_rng(seed)


def random_case(seed, n_samples=200, n_classes=4):
    g = rng(seed)
    return g.integers(0, n_classes, size=n_samples), g.integers(0, n_classes, size=n_samples)


def naive_confusion_matrix(y_true, y_pred, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix


def scores_for(labels, n_classes, seed=0):
    """Random probability rows whose argmax is exactly `labels`."""
    g = rng(seed)
    scores = g.uniform(0.0, 0.5, size=(len(labels), n_classes))
    scores[np.arange(len(labels)), labels] = 1.0
    return scores / scores.sum(axis=1, keepdims=True)


# =============================================================================
# 1. Hand-computed example
# =============================================================================
def test_hand_example_accuracy():
    assert accuracy(Y_TRUE, Y_PRED) == 0.8


def test_hand_example_confusion_matrix():
    np.testing.assert_array_equal(confusion_matrix(Y_TRUE, Y_PRED, 3), [[1, 0, 0], [0, 1, 1], [0, 0, 2]])


def test_hand_example_precision_and_recall():
    precision, recall = precision_recall(Y_TRUE, Y_PRED, 3)
    np.testing.assert_allclose(precision, [1.0, 1.0, 2 / 3], rtol=1e-15)
    np.testing.assert_allclose(recall, [1.0, 0.5, 1.0], rtol=1e-15)


# =============================================================================
# 2. Labels or scores
# =============================================================================
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scores_give_the_same_results_as_their_argmax_labels(seed):
    y_true, labels = random_case(seed)
    scores = scores_for(labels, 4, seed)
    assert accuracy(y_true, scores) == accuracy(y_true, labels)
    np.testing.assert_array_equal(confusion_matrix(y_true, scores, 4), confusion_matrix(y_true, labels, 4))
    for a, b in zip(precision_recall(y_true, scores, 4), precision_recall(y_true, labels, 4)):
        np.testing.assert_array_equal(a, b)


def test_one_hot_predictions_count_as_scores():
    assert accuracy(Y_TRUE, one_hot(Y_PRED, 3)) == 0.8


def test_ties_go_to_the_first_class():
    scores = [[0.5, 0.5, 0.0], [0.2, 0.4, 0.4], [1.0, 1.0, 1.0]]
    np.testing.assert_array_equal(confusion_matrix([0, 1, 0], scores, 3), [[2, 0, 0], [0, 1, 0], [0, 0, 0]])


def test_infinite_scores_are_fine():
    scores = [[1.0, np.inf], [-np.inf, -1.0], [np.inf, -np.inf], [-np.inf, -np.inf]]
    assert accuracy([1, 1, 0, 0], scores) == 1.0


def test_unnormalized_and_negative_scores_work():
    """Only the argmax matters, so logits work as well as probabilities."""
    assert accuracy([2, 0], [[-5.0, -3.0, 7.0], [10.0, -1.0, 0.0]]) == 1.0


def test_integer_and_boolean_score_matrices_are_scores():
    assert accuracy([1, 0], np.array([[0, 3], [5, 1]])) == 1.0
    assert accuracy([1, 0], np.array([[False, True], [True, False]])) == 1.0


@pytest.mark.parametrize("metric", ["accuracy", "confusion_matrix", "precision_recall"])
def test_nan_scores_are_rejected(metric):
    scores = [[0.1, 0.9], [np.nan, 0.5]]
    arguments = ([1, 0], scores) if metric == "accuracy" else ([1, 0], scores, 2)
    with pytest.raises(ValueError, match="y_pred contains NaN scores"):
        globals()[metric](*arguments)


def test_number_of_score_columns_must_match_n_classes():
    with pytest.raises(ValueError, match="y_pred has 2 columns but n_classes is 3"):
        confusion_matrix([0, 1], [[0.1, 0.9], [0.8, 0.2]], 3)


def test_score_matrix_needs_a_column():
    with pytest.raises(ValueError, match="at least one column"):
        accuracy([0, 0], np.empty((2, 0)))


def test_true_labels_are_checked_against_the_number_of_score_columns():
    with pytest.raises(ValueError, match="y_true must be in \\[0, 2\\)"):
        accuracy([0, 2], [[0.1, 0.9], [0.8, 0.2]])


# =============================================================================
# 3. accuracy
# =============================================================================
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_accuracy_equals_the_fraction_of_equal_labels(seed):
    y_true, y_pred = random_case(seed)
    assert accuracy(y_true, y_pred) == sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def test_accuracy_extremes_and_type():
    assert accuracy([0, 1, 2], [0, 1, 2]) == 1.0
    assert accuracy([0, 1, 2], [1, 2, 0]) == 0.0
    result = accuracy([3], [3])
    assert result == 1.0 and type(result) is float


def test_accuracy_needs_no_number_of_classes():
    assert accuracy([0, 1000], [0, 999]) == 0.5


def test_accuracy_of_an_empty_set_is_undefined():
    with pytest.raises(ValueError, match="accuracy of an empty set is undefined"):
        accuracy([], [])
    with pytest.raises(ValueError, match="empty set"):
        accuracy([], np.empty((0, 3)))


def test_accuracy_is_symmetric_for_label_predictions():
    y_true, y_pred = random_case(3)
    assert accuracy(y_true, y_pred) == accuracy(y_pred, y_true)


# =============================================================================
# 4. confusion_matrix
# =============================================================================
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("n_classes", [1, 2, 5, 10])
def test_confusion_matrix_matches_the_naive_loop(seed, n_classes):
    y_true, y_pred = random_case(seed, n_samples=150, n_classes=n_classes)
    np.testing.assert_array_equal(confusion_matrix(y_true, y_pred, n_classes),
                                  naive_confusion_matrix(y_true, y_pred, n_classes))


@pytest.mark.parametrize("seed", [0, 1])
def test_confusion_matrix_properties(seed):
    y_true, y_pred = random_case(seed)
    matrix = confusion_matrix(y_true, y_pred, 4)
    assert matrix.shape == (4, 4) and matrix.dtype == np.int64
    assert matrix.sum() == len(y_true)
    np.testing.assert_array_equal(matrix.sum(axis=1), np.bincount(y_true, minlength=4))
    np.testing.assert_array_equal(matrix.sum(axis=0), np.bincount(y_pred, minlength=4))
    assert np.trace(matrix) / len(y_true) == accuracy(y_true, y_pred)


def test_confusion_matrix_of_swapped_arguments_is_the_transpose():
    y_true, y_pred = random_case(4)
    np.testing.assert_array_equal(confusion_matrix(y_pred, y_true, 4), confusion_matrix(y_true, y_pred, 4).T)


def test_confusion_matrices_of_two_batches_add_up():
    """Why n_classes is required: batch matrices have the same shape and can be summed."""
    y_true, y_pred = random_case(5)
    total = confusion_matrix(y_true, y_pred, 4)
    first = confusion_matrix(y_true[:50], y_pred[:50], 4)
    second = confusion_matrix(y_true[50:], y_pred[50:], 4)
    np.testing.assert_array_equal(first + second, total)


def test_classes_missing_from_the_data_keep_their_rows_and_columns():
    matrix = confusion_matrix([0, 0, 1], [0, 1, 1], 5)
    assert matrix.shape == (5, 5)
    np.testing.assert_array_equal(matrix[2:], 0)
    np.testing.assert_array_equal(matrix[:, 2:], 0)


def test_largest_class_pair_is_counted():
    """The code K*K - 1 is the last bin; minlength must not cut it off."""
    np.testing.assert_array_equal(confusion_matrix([2], [2], 3), [[0, 0, 0], [0, 0, 0], [0, 0, 1]])


def test_empty_confusion_matrix_is_all_zeros():
    np.testing.assert_array_equal(confusion_matrix([], [], 3), np.zeros((3, 3), dtype=np.int64))
    np.testing.assert_array_equal(confusion_matrix([], np.empty((0, 3)), 3), np.zeros((3, 3)))


def test_perfect_predictions_give_a_diagonal_matrix():
    labels = rng(6).integers(0, 6, size=100)
    np.testing.assert_array_equal(confusion_matrix(labels, labels, 6), np.diag(np.bincount(labels, minlength=6)))


# =============================================================================
# 5. precision_recall
# =============================================================================
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_precision_and_recall_match_their_definitions(seed):
    y_true, y_pred = random_case(seed)
    precision, recall = precision_recall(y_true, y_pred, 4)
    for k in range(4):
        predicted_k = y_pred == k
        true_k = y_true == k
        assert precision[k] == pytest.approx(np.sum(predicted_k & true_k) / np.sum(predicted_k), rel=1e-15)
        assert recall[k] == pytest.approx(np.sum(predicted_k & true_k) / np.sum(true_k), rel=1e-15)


def test_swapping_the_arguments_swaps_precision_and_recall():
    y_true, y_pred = random_case(7)
    precision, recall = precision_recall(y_true, y_pred, 4)
    swapped_precision, swapped_recall = precision_recall(y_pred, y_true, 4)
    np.testing.assert_array_equal(precision, swapped_recall)
    np.testing.assert_array_equal(recall, swapped_precision)


def test_zero_over_zero_is_nan_without_a_warning():
    """Class 1 is never predicted (precision 0/0) and has no samples (recall 0/0)."""
    precision, recall = precision_recall([0, 2, 2], [0, 2, 0], 3)
    np.testing.assert_allclose(precision, [0.5, np.nan, 1.0], rtol=1e-15)
    np.testing.assert_allclose(recall, [1.0, np.nan, 0.5], rtol=1e-15)


def test_a_predicted_class_without_samples_has_precision_zero_not_nan():
    precision, recall = precision_recall([0, 0], [0, 1], 2)
    np.testing.assert_array_equal(precision, [1.0, 0.0])
    np.testing.assert_array_equal(recall, [0.5, np.nan])


def test_precision_and_recall_types_and_range():
    y_true, y_pred = random_case(8)
    for values in precision_recall(y_true, y_pred, 4):
        assert values.shape == (4,) and values.dtype == np.float64
        assert np.all((values >= 0) & (values <= 1))


def test_empty_input_gives_all_nan():
    precision, recall = precision_recall([], [], 2)
    assert np.all(np.isnan(precision)) and np.all(np.isnan(recall))


# =============================================================================
# 6. Validation
# =============================================================================
ALL_METRICS = [
    pytest.param(lambda t, p: accuracy(t, p), id="accuracy"),
    pytest.param(lambda t, p: confusion_matrix(t, p, 3), id="confusion_matrix"),
    pytest.param(lambda t, p: precision_recall(t, p, 3), id="precision_recall"),
]


@pytest.mark.parametrize("metric", ALL_METRICS)
def test_lengths_must_match(metric):
    with pytest.raises(ValueError, match="y_true has 3 labels but y_pred has 2 predictions"):
        metric([0, 1, 1], [0, 1])


@pytest.mark.parametrize("metric", ALL_METRICS)
@pytest.mark.parametrize("y_true, y_pred, error, message", [
    ([0, 1.5], [0, 1], ValueError, "y_true must be whole numbers"),
    ([0, 1], [0, 1.5], ValueError, "y_pred must be whole numbers"),
    ([True, False], [1, 0], TypeError, "y_true must be integers"),
    ([1, 0], [True, False], TypeError, "y_pred must be integers"),
    ([-1, 0], [0, 0], ValueError, "y_true must be"),
    ([0, 0], [-1, 0], ValueError, "y_pred must be"),
    ([[0, 1]], [0], ValueError, "y_true must have shape \\(N,\\)"),
    ([0], [[[0.5]]], ValueError, "y_pred must have shape \\(N,\\) or \\(N, K\\)"),
    ([0], 0, ValueError, "y_pred must have shape \\(N,\\) or \\(N, K\\), got \\(\\)"),
    ([0, 1], [["a", "b"], ["c", "d"]], TypeError, "expected real numbers for y_pred"),
], ids=["true_fraction", "pred_fraction", "true_bool", "pred_bool", "true_negative", "pred_negative",
        "true_2d", "pred_3d", "pred_scalar", "pred_strings"])
def test_invalid_labels_and_scores_are_rejected(metric, y_true, y_pred, error, message):
    with pytest.raises(error, match=message):
        metric(y_true, y_pred)


@pytest.mark.parametrize("metric", [confusion_matrix, precision_recall])
@pytest.mark.parametrize("y_true, y_pred, name", [([0, 3], [0, 1], "y_true"), ([0, 1], [3, 1], "y_pred")])
def test_labels_must_be_below_n_classes(metric, y_true, y_pred, name):
    with pytest.raises(ValueError, match=f"{name} must be in \\[0, 3\\)"):
        metric(y_true, y_pred, 3)


@pytest.mark.parametrize("metric", [confusion_matrix, precision_recall])
@pytest.mark.parametrize("n_classes, error, message", [
    (None, TypeError, "n_classes must be an integer, got NoneType"),
    (0, ValueError, "n_classes must be positive"),
    (-1, ValueError, "n_classes must be positive"),
    (3.0, TypeError, "n_classes must be an integer"),
    (True, TypeError, "n_classes must be an integer"),
])
def test_n_classes_is_required_and_validated(metric, n_classes, error, message):
    with pytest.raises(error, match=message):
        metric([0, 1], [0, 1], n_classes)


def test_n_classes_accepts_numpy_integers():
    assert confusion_matrix([0, 1], [0, 1], np.int64(2)).shape == (2, 2)


# =============================================================================
# 7. No modification, new outputs
# =============================================================================
def test_arguments_are_never_modified():
    y_true = np.array([0.0, 1.0, 2.0, 2.0, 1.0])
    scores = scores_for(np.array(Y_PRED), 3)
    y_true.flags.writeable = False
    scores.flags.writeable = False
    copies = y_true.copy(), scores.copy()
    accuracy(y_true, scores)
    confusion_matrix(y_true, scores, 3)
    precision_recall(y_true, scores, 3)
    np.testing.assert_array_equal(y_true, copies[0])
    np.testing.assert_array_equal(scores, copies[1])


def test_outputs_are_new_writable_arrays():
    labels = np.array([0, 1, 1])
    matrix = confusion_matrix(labels, labels, 2)
    precision, recall = precision_recall(labels, labels, 2)
    for array in (matrix, precision, recall):
        assert array.flags.writeable and not np.shares_memory(array, labels)
    assert not np.shares_memory(precision, recall)


def test_lists_tuples_and_float_labels_are_accepted():
    assert accuracy((0, 1, 2), [0.0, 1.0, 1.0]) == pytest.approx(2 / 3)
    np.testing.assert_array_equal(confusion_matrix(np.array([0.0, 1.0]), (1, 1), 2), [[0, 1], [0, 1]])


# =============================================================================
# 8. f1_score
# =============================================================================
def test_f1_hand_example():
    """P = [1, 1, 2/3], R = [1, 1/2, 1] -> F1 = [1, 2/3, 4/5]."""
    np.testing.assert_allclose(f1_score(Y_TRUE, Y_PRED, 3), [1.0, 2 / 3, 0.8], rtol=1e-15)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_f1_is_the_harmonic_mean_of_precision_and_recall(seed):
    y_true, y_pred = random_case(seed)
    precision, recall = precision_recall(y_true, y_pred, 4)
    np.testing.assert_allclose(f1_score(y_true, y_pred, 4), 2 * precision * recall / (precision + recall),
                               rtol=1e-14)


def test_f1_is_zero_when_precision_and_recall_are_zero():
    """The harmonic-mean form would be 0 / 0 here; the count form gives 0."""
    np.testing.assert_array_equal(f1_score([0, 1], [1, 0], 2), [0.0, 0.0])


def test_f1_is_nan_only_for_a_class_without_samples_or_predictions():
    np.testing.assert_array_equal(f1_score([0, 0], [0, 0], 3), [1.0, np.nan, np.nan])


def test_f1_is_low_unless_both_precision_and_recall_are_high():
    """Precision 1 and recall 1/100: the arithmetic mean would be ~0.5."""
    y_true = np.zeros(100, dtype=int)
    y_pred = np.ones(100, dtype=int)
    y_pred[0] = 0
    assert f1_score(y_true, y_pred, 2)[0] == pytest.approx(2 / 101, rel=1e-14)


def test_f1_is_symmetric_in_its_arguments():
    y_true, y_pred = random_case(9)
    np.testing.assert_array_equal(f1_score(y_true, y_pred, 4), f1_score(y_pred, y_true, 4))


def test_f1_types_and_validation():
    result = f1_score([0, 1], [[0.9, 0.1], [0.2, 0.8]], 2)
    assert result.dtype == np.float64 and result.shape == (2,)
    with pytest.raises(TypeError, match="n_classes must be an integer"):
        f1_score([0], [0], None)
    with pytest.raises(ValueError, match="y_true has 2 labels"):
        f1_score([0, 1], [0], 2)


# =============================================================================
# 9. log_loss
# =============================================================================
def test_log_loss_hand_example():
    assert log_loss([1, 0], [[0.2, 0.8], [0.9, 0.1]]) == pytest.approx(-(math.log(0.8) + math.log(0.9)) / 2,
                                                                       rel=1e-15)


@pytest.mark.parametrize("seed", [0, 1])
def test_log_loss_equals_the_sparse_crossentropy_loss(seed):
    g = rng(seed)
    labels = g.integers(0, 5, size=30)
    probabilities = g.dirichlet(np.ones(5), size=30)
    assert log_loss(labels, probabilities) == SparseCategoricalCrossentropy().value(labels, probabilities)


def test_log_loss_rewards_confidence_in_the_right_class():
    assert log_loss([0], [[0.99, 0.01]]) < log_loss([0], [[0.6, 0.4]]) < log_loss([0], [[0.01, 0.99]])


def test_log_loss_is_finite_for_zero_probability_of_the_true_class():
    """Clipping (from the loss) keeps -ln 0 finite: about -ln 1e-12."""
    assert log_loss([0], [[0.0, 1.0]]) == pytest.approx(-math.log(1e-12), rel=1e-9)


def test_log_loss_type_and_validation():
    assert type(log_loss([0], [[1.0, 0.0]])) is float
    with pytest.raises(ValueError):
        log_loss([2], [[0.5, 0.5]])
    with pytest.raises(ValueError):
        log_loss([0], [[1.5, -0.5]])


# =============================================================================
# 10. roc_auc
# =============================================================================
def auc_by_pairs(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    positive, negative = scores[labels == 1], scores[labels == 0]
    total = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return total / (len(positive) * len(negative))


def test_roc_auc_hand_examples():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert roc_auc([0, 1, 0, 1], [0.4, 0.4, 0.1, 0.9]) == 0.875     # one tie counts 1/2


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("n_distinct", [3, 10, 1000])
def test_roc_auc_matches_counting_all_pairs(seed, n_distinct):
    """Few distinct scores means many ties."""
    g = rng(seed)
    labels = g.integers(0, 2, size=60)
    labels[:2] = [0, 1]
    scores = g.integers(0, n_distinct, size=60) / n_distinct
    assert roc_auc(labels, scores) == pytest.approx(auc_by_pairs(labels, scores), rel=1e-14)


def test_roc_auc_extremes():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_roc_auc_depends_only_on_the_order_of_the_scores():
    g = rng(4)
    labels = np.array([0, 1] * 20)
    scores = g.normal(size=40)
    expected = roc_auc(labels, scores)
    assert roc_auc(labels, 3.0 * scores - 7.0) == expected
    assert roc_auc(labels, np.exp(scores)) == expected
    assert roc_auc(labels, 1.0 / (1.0 + np.exp(-scores))) == expected


def test_roc_auc_of_negated_scores_is_one_minus_auc():
    labels = np.array([0, 1] * 15)
    scores = rng(5).normal(size=30)
    assert roc_auc(labels, -scores) == pytest.approx(1.0 - roc_auc(labels, scores), rel=1e-14)


def test_roc_auc_is_invariant_to_the_order_of_the_samples():
    labels = np.array([0, 1] * 15)
    scores = rng(6).normal(size=30)
    order = rng(7).permutation(30)
    assert roc_auc(labels[order], scores[order]) == roc_auc(labels, scores)


def test_roc_auc_accepts_infinite_scores_and_float_labels():
    assert roc_auc([0.0, 1.0], [-np.inf, np.inf]) == 1.0
    assert type(roc_auc([0, 1], [0.0, 1.0])) is float


@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 1], [1]], ids=["only_negative", "only_positive", "single"])
def test_roc_auc_needs_both_classes(labels):
    with pytest.raises(ValueError, match="roc_auc needs both classes"):
        roc_auc(labels, np.linspace(0, 1, len(labels)))


@pytest.mark.parametrize("labels, scores, error, message", [
    ([0, 2], [0.1, 0.2], ValueError, "y_true must be in \\[0, 2\\)"),
    ([0, -1], [0.1, 0.2], ValueError, "y_true must be in"),
    ([True, False], [0.1, 0.2], TypeError, "y_true must be integers"),
    ([0, 1], [0.1, np.nan], ValueError, "scores contain NaN"),
    ([0, 1], [0.1, 0.2, 0.3], ValueError, "scores must have the shape \\(2,\\)"),
    ([0, 1], [[0.1, 0.9], [0.8, 0.2]], ValueError, "scores must have the shape"),
    ([0, 1], ["a", "b"], TypeError, "expected real numbers for scores"),
    ([[0, 1]], [[0.1, 0.2]], ValueError, "y_true must have shape \\(N,\\)"),
], ids=["label_2", "negative", "bool", "nan", "length", "2d_scores", "strings", "2d_labels"])
def test_roc_auc_validation(labels, scores, error, message):
    with pytest.raises(error, match=message):
        roc_auc(labels, scores)


def test_roc_auc_does_not_modify_its_arguments():
    labels = np.array([0, 1, 1, 0])
    scores = np.array([0.3, 0.3, 0.9, 0.1])
    labels.flags.writeable = False
    scores.flags.writeable = False
    roc_auc(labels, scores)
    np.testing.assert_array_equal(scores, [0.3, 0.3, 0.9, 0.1])


# =============================================================================
# 11. Regression metrics
# =============================================================================
REGRESSION_METRICS = [mean_squared_error, root_mean_squared_error, mean_absolute_error,
                      mean_absolute_percentage_error, r2_score]


def test_regression_hand_example():
    """Errors [1, -1] for targets [1, 3]."""
    y_true, y_pred = [1.0, 3.0], [2.0, 2.0]
    assert mean_squared_error(y_true, y_pred) == 1.0
    assert root_mean_squared_error(y_true, y_pred) == 1.0
    assert mean_absolute_error(y_true, y_pred) == 1.0
    assert mean_absolute_percentage_error(y_true, y_pred) == pytest.approx((1 / 1 + 1 / 3) / 2, rel=1e-15)
    assert r2_score(y_true, y_pred) == 0.0       # the prediction is the mean of y_true


def test_mse_squares_before_averaging():
    """Errors of opposite sign must not cancel: mean(e^2), not mean(e)^2."""
    assert mean_squared_error([0.0, 0.0], [1.0, -1.0]) == 1.0
    assert mean_squared_error([0.0, 0.0, 0.0], [3.0, 0.0, 0.0]) == 3.0


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("shape", [(20,), (20, 1), (15, 3)])
def test_mse_and_mae_equal_the_losses_and_numpy_formulas(seed, shape):
    g = rng(seed)
    y_true, y_pred = g.normal(size=shape), g.normal(size=shape)
    assert mean_squared_error(y_true, y_pred) == pytest.approx(np.mean((y_true - y_pred) ** 2), rel=1e-14)
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(np.mean(np.abs(y_true - y_pred)), rel=1e-14)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(math.sqrt(np.mean((y_true - y_pred) ** 2)),
                                                                    rel=1e-14)
    if len(shape) == 2:
        assert mean_squared_error(y_true, y_pred) == pytest.approx(MSE().value(y_true, y_pred), rel=1e-14)
        assert mean_absolute_error(y_true, y_pred) == pytest.approx(MAE().value(y_true, y_pred), rel=1e-14)


def test_rmse_is_in_the_units_of_the_targets():
    y_true = rng(1).normal(size=10)
    assert root_mean_squared_error(100 * y_true, 100 * (y_true + 0.5)) == pytest.approx(50.0, rel=1e-14)


def test_mae_is_less_sensitive_to_one_large_error_than_mse():
    y_true = np.zeros(10)
    y_pred = np.zeros(10)
    y_pred[0] = 10.0
    assert mean_absolute_error(y_true, y_pred) == 1.0 and mean_squared_error(y_true, y_pred) == 10.0


def test_mape_is_relative_and_symmetric_in_sign():
    assert mean_absolute_percentage_error([100.0, -200.0], [110.0, -180.0]) == pytest.approx(0.1, rel=1e-14)
    assert mean_absolute_percentage_error([2.0], [3.0]) == mean_absolute_percentage_error([2000.0], [3000.0])


def test_mape_rejects_zero_targets():
    with pytest.raises(ValueError, match="undefined when y_true contains 0"):
        mean_absolute_percentage_error([1.0, 0.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="contains 0"):
        mean_absolute_percentage_error([-0.0], [1.0])


def test_r2_perfect_mean_and_worse_than_mean():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_score(y_true, y_true) == 1.0
    assert r2_score(y_true, np.full(4, y_true.mean())) == 0.0
    assert r2_score(y_true, y_true[::-1]) == pytest.approx(1 - 20 / 5, rel=1e-14)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_r2_matches_its_definition(seed):
    g = rng(seed)
    y_true, y_pred = g.normal(size=25), g.normal(size=25)
    expected = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    assert r2_score(y_true, y_pred) == pytest.approx(expected, rel=1e-13)


def test_r2_of_two_columns_is_the_mean_of_the_column_scores():
    g = rng(3)
    y_true = g.normal(size=(30, 2)) * [1.0, 50.0]
    y_pred = y_true + g.normal(size=(30, 2))
    per_column = [r2_score(y_true[:, j], y_pred[:, j]) for j in range(2)]
    assert r2_score(y_true, y_pred) == pytest.approx(np.mean(per_column), rel=1e-14)
    assert r2_score(y_true.reshape(-1, 1)[:30], y_pred.reshape(-1, 1)[:30]) == pytest.approx(
        r2_score(y_true.reshape(-1)[:30], y_pred.reshape(-1)[:30]), rel=1e-15)


def test_r2_of_a_constant_target_is_nan_without_a_warning():
    assert math.isnan(r2_score([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]))     # 0 / 0
    assert math.isnan(r2_score([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]))     # x / 0
    assert math.isnan(r2_score([[1.0, 5.0], [2.0, 5.0]], [[1.0, 5.0], [2.0, 4.0]]))


@pytest.mark.parametrize("metric", REGRESSION_METRICS)
def test_regression_metrics_return_python_floats(metric):
    assert type(metric([1.0, 2.0, 4.0], [1.5, 2.0, 3.0])) is float


@pytest.mark.parametrize("metric", REGRESSION_METRICS)
@pytest.mark.parametrize("y_true, y_pred, error, message", [
    ([1.0, 2.0], [[1.0], [2.0]], ValueError, "y_true shape \\(2,\\) does not match y_pred shape \\(2, 1\\)"),
    ([1.0, 2.0], [1.0, 2.0, 3.0], ValueError, "does not match"),
    ([], [], ValueError, "y_true must be a non-empty array"),
    (1.0, 1.0, ValueError, "y_true must be a non-empty array of shape \\(N,\\) or \\(N, M\\), got \\(\\)"),
    ([[[1.0]]], [[[1.0]]], ValueError, "got \\(1, 1, 1\\)"),
    ([1.0, 2.0], [1.0, np.ones(1)[0] * 0 + 1j], TypeError, "expected real numbers for y_pred"),
    (["a"], [1.0], TypeError, "expected real numbers for y_true"),
], ids=["broadcastable", "length", "empty", "scalar", "3d", "complex", "strings"])
def test_regression_metrics_validation(metric, y_true, y_pred, error, message):
    with pytest.raises(error, match=message):
        metric(y_true, y_pred)


@pytest.mark.parametrize("metric", REGRESSION_METRICS)
def test_regression_metrics_do_not_modify_their_arguments(metric):
    y_true = np.array([1.0, 2.0, 4.0])
    y_pred = np.array([1.5, 2.0, 3.0])
    y_true.flags.writeable = False
    y_pred.flags.writeable = False
    metric(y_true, y_pred)
    np.testing.assert_array_equal(y_true, [1.0, 2.0, 4.0])
    np.testing.assert_array_equal(y_pred, [1.5, 2.0, 3.0])


def test_nan_propagates_in_regression_metrics():
    assert math.isnan(mean_squared_error([1.0, np.nan], [1.0, 2.0]))
    assert math.isnan(mean_absolute_error([1.0, 2.0], [np.nan, 2.0]))
