"""Data utilities: one-hot encoding, train/test split, mini-batches, `DataLoader`.

    X_train, X_test, y_train, y_test = train_test_split(X, y, 0.2, random_generator=rng)
    for epoch in range(n_epochs):
        for X_batch, y_batch in iterate_minibatches(X_train, y_train, 64, random_generator=rng):
            network.backward(loss.gradient(y_batch, network.forward(X_batch, training=True)))
            optimizer.step()

All randomness comes from an explicit np.random.Generator; the global
``np.random`` state is never used. No function modifies its arguments, and
every returned array is new (fancy indexing ``X[indices]`` always copies).

Batches of X are float64 (they are the network input). `train_test_split`
keeps the dtype of X, so uint8 pixels stay small. y always keeps its dtype,
because it may hold integer labels for `SparseCategoricalCrossentropy`.

`DataLoader` is the memory-saving way to get mini-batches: it keeps X in
the dtype it was given (e.g. uint8 pixels, 8x smaller than float64) and
converts only one batch at a time:

    loader = DataLoader(X_uint8, y, batch_size=64, random_generator=rng,
                        transform=lambda X_batch: X_batch / 255)
    for X_batch, y_batch in loader:          # a new order on every pass
        ...

Math: docs/chapters/data.tex.
"""

import math

import numpy as np

from mlkit._validation import _REAL_DTYPE_KINDS, as_float_array, class_labels, finite_float, positive_int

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
    """Like `_paired_arrays`, but with X converted to float64."""
    X, y = _paired_arrays(X, y)
    return as_float_array(X, "X"), y


def _paired_arrays(X, y):
    """Return ``(X, y)`` as arrays with the same number of rows, or raise.

    Neither is converted: X may be stored in a small dtype such as uint8,
    and y may hold integer labels, which must stay integers.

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
    X, y = np.asarray(X), np.asarray(y)
    if X.dtype.kind not in _REAL_DTYPE_KINDS:
        raise TypeError(f"expected real numbers for X, got an array of dtype {X.dtype}")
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
        X (array_like): Inputs, shape (N, ...); dtype kept.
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
    X, y = _paired_arrays(X, y)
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


class DataLoader:
    """Mini-batches from data kept in its own dtype, converted batch by batch.

    `iterate_minibatches` converts the whole X to float64 first: for MNIST
    stored as uint8 pixels that is a second copy 8 times larger than the
    data (40 MB -> 323 MB). A DataLoader keeps a reference to X as given and
    converts only the rows of the current batch:

        X_batch = X[indices].astype(float64)      # the batch's rows only
        X_batch = transform(X_batch)              # if a transform is given

    so the memory for the inputs is the stored data plus one float64 batch.

    Every pass (every ``for ... in loader``) covers the data once. Without
    `random_generator` the rows keep their order; with it, every pass draws
    a new permutation from the generator, so two passes give two orders and
    the same seed gives the same sequence of orders.

    The DataLoader neither copies nor modifies X and y. It keeps references,
    so changing the caller's arrays later changes the batches (as in
    PyTorch); pass a copy if that is not wanted.

    Args:
        X (array_like): Inputs, shape (N, ...), N >= 1, real numbers of any
            dtype (bool, int, uint, float). Not converted as a whole.
        y (array_like): Targets, shape (N, ...); dtype kept, batches are
            ``y[indices]``.
        batch_size (int, optional): Rows per batch, >= 1. Default 32. The
            last batch is smaller if batch_size does not divide N.
        random_generator (np.random.Generator, optional): Shuffle on every
            pass if given. Default None (no shuffling).
        drop_last (bool, optional): Skip a last batch that is smaller than
            batch_size. Default False.
        transform (callable, optional): Applied to every float64 X batch,
            e.g. ``lambda X_batch: X_batch / 255``; must return an array
            with the same number of rows. Default None (no transform).

    Attributes:
        batch_size (int): Read-only.
        drop_last (bool): Read-only.
        shuffle (bool): Whether a `random_generator` was given (read-only).
        n_samples (int): Number of rows N (read-only).

    Raises:
        TypeError: If X does not contain real numbers, `batch_size` is not an
            integer, `random_generator` is neither None nor a Generator,
            `drop_last` is not a bool, or `transform` is neither None nor
            callable. During iteration: if a transform returns something
            that is not an array of real numbers.
        ValueError: If X or y is 0-dimensional, they have different numbers
            of rows, X has no rows, or `batch_size` is not positive. During
            iteration: if a transform changes the number of rows.
    """

    def __init__(self, X, y, batch_size=32, *, random_generator=None, drop_last=False, transform=None):
        # Not converted: keeping X in its own dtype is the point of the class.
        X, y = _paired_arrays(X, y)
        if len(X) == 0:
            raise ValueError("a DataLoader needs at least one sample")
        batch_size = positive_int(batch_size, "batch_size")
        if random_generator is not None:
            _check_generator(random_generator)
        if not isinstance(drop_last, (bool, np.bool_)):
            raise TypeError(f"drop_last must be a bool, got {type(drop_last).__name__}")
        if transform is not None and not callable(transform):
            raise TypeError(f"transform must be callable or None, got {type(transform).__name__}")

        # References, not copies (see the class docstring).
        self._X, self._y = X, y
        self._batch_size = batch_size
        self._random_generator = random_generator
        self._drop_last = bool(drop_last)
        self._transform = transform

    @property
    def batch_size(self):
        """int: Rows per batch (read-only)."""
        return self._batch_size

    @property
    def drop_last(self):
        """bool: Whether an incomplete last batch is skipped (read-only)."""
        return self._drop_last

    @property
    def shuffle(self):
        """bool: Whether every pass draws a new order (read-only)."""
        return self._random_generator is not None

    @property
    def n_samples(self):
        """int: Number of rows N (read-only)."""
        return len(self._X)

    def __len__(self):
        """Number of batches per pass: ceil(N / batch_size), or N // batch_size with drop_last."""
        if self._drop_last:
            return self.n_samples // self._batch_size
        return -(-self.n_samples // self._batch_size)      # ceil without floats

    def __iter__(self):
        """Yield ``(X_batch, y_batch)`` pairs covering the data once.

        X_batch is a new float64 array (after the transform), y_batch a new
        array with y's dtype. The order is drawn when the first batch is
        requested.
        """
        n_samples = self.n_samples
        # __iter__ runs at the start of every for loop: a new order per pass.
        order = (np.arange(n_samples) if self._random_generator is None
                 else self._random_generator.permutation(n_samples))
        for start in range(0, n_samples, self._batch_size):
            indices = order[start:start + self._batch_size]
            if self._drop_last and len(indices) < self._batch_size:
                return
            # Fancy indexing copies the batch's rows in their stored dtype;
            # copy=False avoids a second copy when X is already float64.
            X_batch = self._X[indices].astype(np.float64, copy=False)
            if self._transform is not None:
                X_batch = as_float_array(self._transform(X_batch), "the transformed batch")
                if X_batch.ndim == 0 or len(X_batch) != len(indices):
                    rows = "no rows" if X_batch.ndim == 0 else f"{len(X_batch)} rows"
                    raise ValueError(
                        f"transform must keep the number of rows: got {rows} from a batch of {len(indices)}"
                    )
            yield X_batch, self._y[indices]

    def __repr__(self):
        return (f"DataLoader(n_samples={self.n_samples}, batch_size={self._batch_size}, "
                f"shuffle={self.shuffle}, drop_last={self._drop_last})")
