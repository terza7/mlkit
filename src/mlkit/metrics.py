"""Metrics: how good are the predictions, in numbers a person can read.

Classification: accuracy, confusion matrix, precision and recall, F1, log
loss, ROC-AUC (binary). Regression: MSE, RMSE, MAE, R^2, MAPE.

    probabilities = network.forward(X_test)
    accuracy(y_test, probabilities)                  # fraction of correct predictions
    confusion_matrix(y_test, probabilities, 10)      # which digits are confused
    precision, recall = precision_recall(y_test, probabilities, 10)

A loss is what training minimizes: it is differentiable. A metric is what a
person reads: "97.8 % of the test digits are right". Metrics are not
differentiable (argmax is a step function), so they cannot replace the loss.

Every classification metric takes

* ``y_true``: the true class labels, shape (N,), whole numbers in [0, K);
* ``y_pred``: either predicted labels, shape (N,), or class scores such as
  softmax probabilities, shape (N, K), turned into labels by a row-wise
  argmax. On a tie the first (lowest) class wins, as in ``np.argmax``.

(`log_loss` and `roc_auc` need probabilities or scores, not labels.) Every
regression metric takes ``y_true`` and ``y_pred`` of the same shape, (N,) or
(N, M), and averages over all N samples.

Math: docs/chapters/metrics.tex.
"""
import math
import numpy as np

from mlkit._validation import as_float_array, class_labels, positive_int
from mlkit.losses import SparseCategoricalCrossentropy


def _predicted_labels(y_pred, n_classes):
    """Return the predicted labels and the number of classes.

    Args:
        y_pred (array_like): Labels, shape (N,), or scores, shape (N, K).
        n_classes (int or None): K if the caller knows it, else None.

    Returns:
        tuple[np.ndarray, int or None]: Labels as an ``np.intp`` array of
        shape (N,), and K: ``n_classes``, or the number of score columns
        when it was None and `y_pred` is 2-D; None if it stays unknown
        (1-D `y_pred` without `n_classes`).

    Raises:
        TypeError: If `y_pred` does not contain real numbers (scores) or
            integers (labels).
        ValueError: If `y_pred` is neither 1-D nor 2-D, has no columns, has a
            number of columns different from `n_classes`, contains NaN
            scores, or contains labels outside [0, n_classes).
    """
    y_pred = np.asarray(y_pred)

    if y_pred.ndim == 2:
        scores = as_float_array(y_pred, "y_pred")
        n_columns = scores.shape[1]
        if n_columns == 0:
            raise ValueError(f"y_pred must have at least one column (class), got shape {scores.shape}")
        if n_classes is not None and n_columns != n_classes:
            raise ValueError(f"y_pred has {n_columns} columns but n_classes is {n_classes}")
        # np.argmax returns the position of the first NaN, so a broken network
        # would look as if it predicted a class. inf is fine: the largest
        # score is still well defined.
        if np.isnan(scores).any():
            raise ValueError("y_pred contains NaN scores; the predicted class is undefined")
        # On a tie, argmax returns the first (lowest) class.
        return scores.argmax(axis=1), n_columns

    if y_pred.ndim == 1:
        return class_labels(y_pred, n_classes, "y_pred"), n_classes

    raise ValueError(f"y_pred must have shape (N,) or (N, K), got {y_pred.shape}")


def _true_and_predicted(y_true, y_pred, n_classes):
    """Validate both arguments together; return ``(true, predicted, K)``.

    Shared by every metric, so the rules are the same everywhere. `y_pred`
    is read first: when it holds scores, its number of columns is K, and
    `y_true` is then checked against that K.

    Args:
        y_true (array_like): True labels, shape (N,).
        y_pred (array_like): Predicted labels (N,) or scores (N, K).
        n_classes (int or None): K, already validated by the caller (a
            positive Python int), or None if not known.

    Returns:
        tuple[np.ndarray, np.ndarray, int or None]: Both label arrays
        (``np.intp``, shape (N,)) and K (None if still unknown).

    Raises:
        TypeError, ValueError: For invalid labels or scores (see
            `_predicted_labels` and `class_labels`), or if the two arrays
            have different lengths.
    """
    predicted, n_classes = _predicted_labels(y_pred, n_classes)
    true = class_labels(y_true, n_classes, "y_true")
    if len(true) != len(predicted):
        raise ValueError(f"y_true has {len(true)} labels but y_pred has {len(predicted)} predictions")
    return true, predicted, n_classes


def accuracy(y_true, y_pred):
    """Fraction of samples whose predicted class equals the true class.

        accuracy = (1 / N) * sum_n [ predicted_n == true_n ]

    The number of classes is not needed: with label predictions only
    non-negative labels are required, with scores K is their number of
    columns.

    Args:
        y_true (array_like): True labels, shape (N,), N >= 1.
        y_pred (array_like): Predicted labels (N,) or scores (N, K).

    Returns:
        float: A Python float in [0, 1].

    Raises:
        TypeError, ValueError: For invalid arguments (see
            `_true_and_predicted`).
        ValueError: If N = 0: the accuracy of no samples is 0 / 0,
            undefined.
    """
    true, predicted, _ = _true_and_predicted(y_true, y_pred, None)
    if len(true) == 0:
        raise ValueError("accuracy of an empty set is undefined")
    # float(...): a Python float, not np.float64, like the losses' value().
    return float(np.mean(true == predicted))


def confusion_matrix(y_true, y_pred, n_classes):
    """Count, for every pair of classes, how often true class i was predicted as j.

        C[i, j] = number of samples with true class i and predicted class j

    Properties: the entries sum to N, row i sums to the number of samples
    of class i, and ``trace(C) / N`` is the accuracy.

    `n_classes` is required: without it, a class that happens to be missing
    from a test batch would make the matrix smaller, and matrices of two
    batches could not be added.

    Args:
        y_true (array_like): True labels, shape (N,).
        y_pred (array_like): Predicted labels (N,) or scores (N, K).
        n_classes (int): K >= 1 (None is rejected).

    Returns:
        np.ndarray: New int64 array of shape (K, K). N = 0 gives all zeros.

    Raises:
        TypeError: If `n_classes` is not an integer (None included), or for
            invalid arguments (see `_true_and_predicted`).
        ValueError: For invalid arguments (see `_true_and_predicted`).
    """
    # Checked here: _true_and_predicted accepts None (for accuracy) and
    # expects an already validated K.
    n_classes = positive_int(n_classes, "n_classes")
    true, predicted, n_classes = _true_and_predicted(y_true, y_pred, n_classes)
    # Encode the pair (i, j) as the single number i * K + j (each pair has its
    # own code in [0, K^2)), count the codes, and reshape the counts so that
    # code i * K + j lands in row i, column j. minlength keeps K^2 counts
    # even when the largest codes never occur.
    counts = np.bincount(n_classes * true + predicted, minlength=n_classes ** 2)
    return counts.reshape(n_classes, n_classes).astype(np.int64)


def precision_recall(y_true, y_pred, n_classes):
    """Per-class precision and recall.

        precision_k = C[k, k] / sum_i C[i, k]    (of the samples predicted as k, how many are k)
        recall_k    = C[k, k] / sum_j C[k, j]    (of the samples of class k, how many were found)

    A class that is never predicted has precision 0 / 0, and a class with no
    samples has recall 0 / 0; these entries are NaN, without a warning.

    Args:
        y_true (array_like): True labels, shape (N,).
        y_pred (array_like): Predicted labels (N,) or scores (N, K).
        n_classes (int): K >= 1.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(precision, recall)``, two new
        float64 arrays of shape (K,).

    Raises:
        TypeError, ValueError: For invalid arguments (see
            `confusion_matrix`).
    """
    matrix = confusion_matrix(y_true, y_pred, n_classes)
    correct = np.diag(matrix).astype(np.float64)
    predicted_per_class = matrix.sum(axis=0)    # column sums: how often class k was predicted
    true_per_class = matrix.sum(axis=1)         # row sums: how many samples class k has
    # C[k, k] <= both sums, so a zero denominator always comes with a zero
    # numerator: only 0 / 0 (invalid -> NaN) can occur, never x / 0 with x != 0.
    with np.errstate(invalid="ignore"):
        precision = correct / predicted_per_class
        recall = correct / true_per_class
    return precision, recall


# =============================================================================
# Part B, classification: F1, log loss, ROC-AUC
# =============================================================================
def f1_score(y_true, y_pred, n_classes):
    """Per-class F1 score, the harmonic mean of precision and recall.

        F1_k = 2 P_k R_k / (P_k + R_k) = 2 C[k, k] / (sum of row k + sum of column k)

    The second form is used: it needs no precision or recall, and it is
    defined (0) when P_k = R_k = 0, where the first form is 0 / 0. Only a
    class that has no samples and is never predicted gets 0 / 0, i.e. NaN
    (without a warning).

    Args:
        y_true (array_like): True labels, shape (N,).
        y_pred (array_like): Predicted labels (N,) or scores (N, K).
        n_classes (int): K >= 1.

    Returns:
        np.ndarray: New float64 array of shape (K,), values in [0, 1] or NaN.

    Raises:
        TypeError, ValueError: For invalid arguments (see `confusion_matrix`).
    """
    matrix = confusion_matrix(y_true, y_pred, n_classes)
    correct = np.diag(matrix).astype(np.float64)
    # C[k, k] is part of both row k and column k, so a zero denominator comes
    # with a zero numerator: only 0 / 0 (invalid -> NaN) can occur.
    with np.errstate(invalid="ignore"):
        return 2.0 * correct / (matrix.sum(axis=1) + matrix.sum(axis=0))


def log_loss(y_true, probabilities):
    """Mean negative log-probability of the true class (categorical cross-entropy).

        log_loss = -(1 / N) * sum_n ln p[n, y_n]

    This is exactly `SparseCategoricalCrossentropy.value`, reused rather than
    reimplemented, so clipping and validation are the same as in training.
    Unlike accuracy it rewards confidence in the right class and punishes
    confidence in a wrong one.

    Args:
        y_true (array_like): True labels, shape (N,), N >= 1.
        probabilities (array_like): Shape (N, K), probabilities in [0, 1]
            (e.g. softmax output). Rows are not required to sum to 1, as in
            the loss.

    Returns:
        float: A Python float >= 0.

    Raises:
        TypeError, ValueError: For invalid arguments (see
            `SparseCategoricalCrossentropy`).
    """
    # Reused, not reimplemented: clipping and validation stay the same as in
    # training, and a fix to the loss reaches the metric too.
    return SparseCategoricalCrossentropy().value(y_true, probabilities)


def roc_auc(y_true, scores):
    """Area under the ROC curve for a binary problem.

    Equal to the probability that a randomly chosen positive sample gets a
    higher score than a randomly chosen negative one (ties count 1/2):

        AUC = (1 / (n_pos * n_neg)) * sum over pairs (pos, neg) of
              [s_pos > s_neg] + 1/2 [s_pos == s_neg]

    Computed in O(N log N) from ranks (Mann-Whitney U statistic): with the
    scores ranked 1..N, tied scores getting the average of their ranks, and
    R_pos the sum of the ranks of the positive samples,

        AUC = (R_pos - n_pos (n_pos + 1) / 2) / (n_pos * n_neg).

    0.5 is random guessing, 1.0 a perfect ranking, 0.0 a perfectly inverted
    one. Only the order of the scores matters, not their scale.

    Args:
        y_true (array_like): Labels 0 (negative) and 1 (positive), shape (N,).
        scores (array_like): Real scores, shape (N,): a higher score means
            "more likely positive" (e.g. a sigmoid output). No NaN.

    Returns:
        float: A Python float in [0, 1].

    Raises:
        TypeError: If the labels are not integers or the scores not real.
        ValueError: If the shapes differ or are not (N,), a label is not 0
            or 1, a score is NaN, or one class is missing (then AUC is
            undefined: there are no pairs).
    """
    labels = class_labels(y_true, 2, "y_true")
    scores = as_float_array(scores, "scores")
    if scores.shape != labels.shape:
        raise ValueError(f"scores must have the shape {labels.shape} of y_true, got {scores.shape}")
    # Every comparison with NaN is False, so a NaN score has no place in the order.
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN; their order is undefined")
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"roc_auc needs both classes, got {n_pos} positive and {n_neg} negative samples"
        )

    # Average ranks with ties: a group of `count` equal scores with `before`
    # smaller scores occupies ranks before + 1 .. before + count, whose mean
    # is before + (count + 1) / 2.
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    before = np.cumsum(counts) - counts
    ranks = (before + (counts + 1) / 2)[inverse]

    # The rank of a positive sample is 1 + (number of smaller scores); the
    # smaller positive scores add up to 0 + 1 + ... + (n_pos - 1) over all
    # positives, so R_pos - n_pos (n_pos + 1) / 2 counts the pairs with
    # s_pos > s_neg (ties counting 1/2 through the average ranks).
    rank_sum = ranks[labels == 1].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# =============================================================================
# Part B, regression: MSE, RMSE, MAE, R^2, MAPE
# =============================================================================
def _regression_arrays(y_true, y_pred):
    """Return ``(y_true, y_pred)`` as float64 arrays of the same shape, or raise.

    Args:
        y_true (array_like): Targets, shape (N,) or (N, M).
        y_pred (array_like): Predictions, the same shape.

    Returns:
        tuple[np.ndarray, np.ndarray]: Both arrays (not copies).

    Raises:
        TypeError: If either does not contain real numbers.
        ValueError: If `y_true` is not 1-D or 2-D or is empty, or the shapes
            differ (no broadcasting: a (N,) target against (N, 1)
            predictions would silently compare every pair).
    """
    y_true = as_float_array(y_true, "y_true")
    y_pred = as_float_array(y_pred, "y_pred")
    if y_true.ndim not in (1, 2) or y_true.size == 0:
        raise ValueError(f"y_true must be a non-empty array of shape (N,) or (N, M), got {y_true.shape}")
    # The same shape is required, so y_pred needs no checks of its own.
    # No broadcasting: (N,) - (N, 1) would give an (N, N) array of differences.
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true shape {y_true.shape} does not match y_pred shape {y_pred.shape}")
    return y_true, y_pred


def mean_squared_error(y_true, y_pred):
    """MSE = mean over all elements of (y_pred - y_true)^2.

    Returns:
        float: A Python float >= 0.

    Raises:
        TypeError, ValueError: See `_regression_arrays`.
    """
    y_true, y_pred = _regression_arrays(y_true, y_pred)
    return float(np.mean((y_pred - y_true) ** 2))


def root_mean_squared_error(y_true, y_pred):
    """RMSE = sqrt(MSE), in the units of the targets.

    Returns:
        float: A Python float >= 0.

    Raises:
        TypeError, ValueError: See `_regression_arrays`.
    """
    return math.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true, y_pred):
    """MAE = mean over all elements of |y_pred - y_true|.

    Less sensitive to outliers than MSE: an error of 10 counts 10 times an
    error of 1, not 100 times.

    Returns:
        float: A Python float >= 0.

    Raises:
        TypeError, ValueError: See `_regression_arrays`.
    """
    y_true, y_pred = _regression_arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_pred - y_true)))


def r2_score(y_true, y_pred):
    """Coefficient of determination R^2 = 1 - SS_res / SS_tot.

        SS_res = sum (y_true - y_pred)^2,   SS_tot = sum (y_true - mean(y_true))^2

    1 is a perfect fit, 0 is as good as always predicting the mean of
    y_true, and it is negative for a model worse than that. For 2-D targets
    (N, M), R^2 is computed per column and the M values are averaged.

    If a column of y_true is constant, SS_tot = 0 and R^2 of that column is
    undefined: NaN (without a warning), and so is the average.

    Returns:
        float: A Python float <= 1, or NaN.

    Raises:
        TypeError, ValueError: See `_regression_arrays`.
    """
    y_true, y_pred = _regression_arrays(y_true, y_pred)
    if y_true.ndim == 1:                     # one case only: columns
        y_true, y_pred = y_true.reshape(-1, 1), y_pred.reshape(-1, 1)
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    # A constant column has ss_tot = 0: x / 0 (divide) or 0 / 0 (invalid).
    # Both are replaced by NaN, as documented.
    with np.errstate(divide="ignore", invalid="ignore"):
        per_column = np.where(ss_tot == 0, np.nan, 1.0 - ss_res / ss_tot)
    return float(per_column.mean())


def mean_absolute_percentage_error(y_true, y_pred):
    """MAPE = mean over all elements of |y_pred - y_true| / |y_true|.

    Returned as a fraction, not in percent: 0.05 means 5 %. Meaningful only
    for targets far from 0, since it divides by them.

    Returns:
        float: A Python float >= 0.

    Raises:
        TypeError, ValueError: See `_regression_arrays`.
        ValueError: If any y_true is 0 (the relative error is undefined).
    """
    y_true, y_pred = _regression_arrays(y_true, y_pred)
    if np.any(y_true == 0):
        raise ValueError("mean_absolute_percentage_error is undefined when y_true contains 0")
    return float(np.mean(np.abs(y_pred - y_true) / np.abs(y_true)))
