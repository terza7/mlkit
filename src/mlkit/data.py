"""Data utilities: one-hot encoding, train/test split, mini-batches.

    X_train, X_test, y_train, y_test = train_test_split(X, y, 0.2, random_generator=rng)
    for epoch in range(n_epochs):
        for X_batch, y_batch in iterate_minibatches(X_train, y_train, 64, random_generator=rng):
            network.backward(loss.gradient(y_batch, network.forward(X_batch, training=True)))
            optimizer.step()

All randomness comes from an explicit np.random.Generator; the global
``np.random`` state is never used. No function modifies its arguments, and
every returned array is new (fancy indexing ``X[indices]`` always copies).

X is always converted to float64 (it is the network input). y keeps its
dtype, because it may hold integer labels for
`SparseCategoricalCrossentropy`.

Math: docs/chapters/data.tex.
"""

import math

import numpy as np

from mlkit._validation import as_float_array, class_labels, finite_float, positive_int

# Relative tolerance for ceil(test_fraction * N): the product of two floats
# can land just above a whole number (0.28 * 25 = 7.000000000000001), and
# ceil would then add a whole extra test row.
_SPLIT_TOLERANCE = 1e-12


def one_hot(labels, n_classes):
    """Encode integer class labels as one-hot rows.

    Example: ``one_hot([2, 0], 3)`` is ``[[0, 0, 1], [1, 0, 0]]``.

    Args:
        labels (array_like): Class indices, shape (N,), whole numbers in
            [0, n_classes). N = 0 gives an array of shape (0, n_classes).
        n_classes (int): Number of classes K >= 1.

    Returns:
        np.ndarray: New float64 array of shape (N, K). Row n has a 1 in column
        ``labels[n]`` and 0 everywhere else.

    Raises:
        TypeError: If `n_classes` is not an integer or `labels` are not
            numbers (bools included; see `class_labels`).
        ValueError: If `n_classes` is not positive, or `labels` is not 1-D,
            contains a value that is not a whole number or lies outside
            [0, n_classes).
    """
    n_classes = positive_int(n_classes, "n_classes")
    labels = class_labels(labels, n_classes)
    # Row i of the identity matrix has its 1 in column i; indexing with the
    # labels picks one such row per sample (and returns a new array).
    return np.eye(n_classes)[labels]


def _check_same_length(X, y):
    """Return ``(X, y)`` as arrays with the same number of rows, or raise.

    X is converted to float64 (inputs). y is not converted: it may hold
    integer labels, which must stay integers.

    Args:
        X (array_like): Inputs, shape (N, ...).
        y (array_like): Targets, shape (N, ...).

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(X, y)``. Not copies: callers only
        index them, which copies.

    Raises:
        TypeError: If X does not contain real numbers.
        ValueError: If X or y is 0-dimensional (a scalar has no rows), or
            their numbers of rows differ.
    """
    X = as_float_array(X, "X")
    y = np.asarray(y)
    # len() of a 0-d array raises TypeError, so this comes first.
    if X.ndim == 0 or y.ndim == 0:
        raise ValueError(
            f"X and y must have at least one dimension (one row per sample), "
            f"got shapes {X.shape} and {y.shape}"
        )
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
    return X, y


def _check_generator(random_generator):
    """Raise TypeError unless `random_generator` is an np.random.Generator.

    A legacy ``np.random.RandomState`` and an int seed are rejected on
    purpose: the library takes randomness only from an explicit Generator
    (same rule and message as `Dense` and the initializers).
    """
    if not isinstance(random_generator, np.random.Generator):
        raise TypeError(
            f"random_generator must be a np.random.Generator, got {type(random_generator).__name__}"
        )


def train_test_split(X, y, test_fraction=0.2, *, random_generator):
    """Shuffle the rows and split them into a training and a test set.

    One permutation is applied to X and y together, so their rows stay
    paired. The test set gets ``ceil(test_fraction * N)`` rows (at least
    one), the training set the rest. The product is computed with a tiny
    tolerance, so 0.28 of 25 rows is exactly 7 test rows, although
    ``0.28 * 25`` is 7.000000000000001 in floating point.

    Args:
        X (array_like): Inputs, shape (N, ...); converted to float64.
        y (array_like): Targets, shape (N, ...): labels or one-hot rows;
            dtype kept.
        test_fraction (float, optional): Fraction of rows for the test set,
            strictly between 0 and 1. Default 0.2.
        random_generator (np.random.Generator): Source of the permutation.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ``(X_train, X_test, y_train, y_test)``, all new arrays (same order
        as in scikit-learn).

    Raises:
        TypeError: If `random_generator` is not a Generator, X does not
            contain real numbers, or `test_fraction` is not a real number
            (bools included).
        ValueError: If X and y have different numbers of rows, `test_fraction`
            is not finite or not in (0, 1), or the split would leave the
            training set empty (fewer than 2 rows, or a fraction so close to
            1 that every row goes to the test set).
    """
    X, y = _check_same_length(X, y)
    _check_generator(random_generator)
    test_fraction = finite_float(test_fraction, "test_fraction")
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be strictly between 0 and 1, got {test_fraction}")

    n_samples = len(X)
    # For n_samples >= 1 this is at least 1: the ceiling of a positive number.
    n_test = math.ceil(test_fraction * n_samples * (1 - _SPLIT_TOLERANCE))
    if n_test >= n_samples:
        raise ValueError(
            f"test_fraction={test_fraction} of {n_samples} rows gives {n_test} test rows "
            "and leaves an empty training set"
        )

    order = random_generator.permutation(n_samples)
    test_indices, train_indices = order[:n_test], order[n_test:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def iterate_minibatches(X, y, batch_size, *, random_generator=None, drop_last=False):
    """Return an iterator over ``(X_batch, y_batch)`` pairs covering the data once.

    One call is one epoch: every row appears in exactly one batch. Without
    `random_generator` the rows keep their order; with it, a new permutation
    is drawn on every call, i.e. every epoch gets a new order.

    The arguments are checked, and the order is drawn, when this function is
    called, not when the first batch is requested. (A function containing
    ``yield`` would run none of its code before the first ``next()``; that is
    why the loop lives in the private generator `_batches`.)

    Args:
        X (array_like): Inputs, shape (N, ...); converted to float64.
        y (array_like): Targets, shape (N, ...); dtype kept.
        batch_size (int): Rows per batch, >= 1. The last batch is smaller
            if batch_size does not divide N.
        random_generator (np.random.Generator, optional): Shuffle if given.
            Default None (no shuffling).
        drop_last (bool, optional): Skip a last batch that is smaller than
            batch_size. Default False.

    Returns:
        Iterator[tuple[np.ndarray, np.ndarray]]: ``ceil(N / batch_size)``
        batches (``N // batch_size`` with `drop_last`); none for N = 0. Each
        batch is a new pair of arrays.

    Raises:
        TypeError: If `batch_size` is not an integer, `random_generator` is
            neither None nor a Generator, `drop_last` is not a bool, or X
            does not contain real numbers.
        ValueError: If `batch_size` is not positive, or X and y have
            different numbers of rows.
    """
    X, y = _check_same_length(X, y)
    batch_size = positive_int(batch_size, "batch_size")
    if random_generator is not None:
        _check_generator(random_generator)
    if not isinstance(drop_last, (bool, np.bool_)):
        raise TypeError(f"drop_last must be a bool, got {type(drop_last).__name__}")

    n_samples = len(X)
    order = np.arange(n_samples) if random_generator is None else random_generator.permutation(n_samples)
    return _batches(X, y, batch_size, order, bool(drop_last))


def _batches(X, y, batch_size, order, drop_last):
    """Yield the batches of `iterate_minibatches` (arguments already checked).

    Args:
        X (np.ndarray): Inputs, N rows.
        y (np.ndarray): Targets, N rows.
        batch_size (int): Rows per batch.
        order (np.ndarray): Permutation of ``range(N)``: the epoch's order.
        drop_last (bool): Skip a last, incomplete batch.

    Yields:
        tuple[np.ndarray, np.ndarray]: ``(X[indices], y[indices])``; indexing
        with an index array copies, so a batch never shares memory with X or y.
    """
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        if drop_last and len(indices) < batch_size:
            return
        yield X[indices], y[indices]
