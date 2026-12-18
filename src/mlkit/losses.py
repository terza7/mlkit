"""Loss functions: the scalar that training minimizes, and its gradient.

A loss compares targets ``y_true`` with model outputs ``y_pred`` (shape
``(n_samples, n_outputs)``) and provides

* ``value(y_true, y_pred)``: the loss as a Python float;
* ``gradient(y_true, y_pred)``: ``dL/dy_pred``, a new float64 array with the
  shape of ``y_pred``. This is the upstream gradient that starts
  backpropagation through the network.

Conventions
-----------
* **The loss owns the averaging.** The value is a mean and the gradient
  already contains the factor ``1/n``. Element-wise losses (`MSE`, `MAE`,
  `Huber`, `BinaryCrossentropy`, `BinaryHinge`) average over all
  ``M = n_samples * n_outputs`` elements. Categorical losses
  (`CategoricalCrossentropy`, `SparseCategoricalCrossentropy`,
  `CategoricalHinge`) sum over the classes of a sample and average over the
  ``N = n_samples`` samples. Layers therefore never divide by the batch size.
* ``y_pred`` must be a non-empty 2-D array. ``y_true`` must have the same
  shape, except for `SparseCategoricalCrossentropy` (integer labels of shape
  ``(n_samples,)``). There is no broadcasting.
* Cross-entropy losses take *probabilities* (the output of a `Sigmoid` or
  `Softmax` layer), clipped to ``[1e-12, 1 - 1e-12]`` before the logarithm.
  Hinge losses take raw *scores*.
* No method modifies its arguments. Every array argument is converted to
  float64; non-real data (strings, ``None``, complex) raise TypeError.
* NaN or infinite inputs give NaN or infinite results silently (no
  RuntimeWarning, e.g. for ``inf - inf``). A result that truly exceeds the
  float64 range (e.g. MSE of residuals ~1e200) overflows with a warning.

Math and derivations: docs/chapters/losses.tex.
"""

import numpy as np

from mlkit._validation import as_float_array, finite_float


PROBABILITY_CLIP = 1e-12
"""Probabilities are clipped to ``[PROBABILITY_CLIP, 1 - PROBABILITY_CLIP]``
before ``log`` and division, so ``log(0) = -inf`` and division by zero never
happen. ``-log(1e-12) ~ 27.6`` bounds the loss of a single element."""

ROW_SUM_TOLERANCE = 1e-6
"""Allowed deviation of a `CategoricalCrossentropy` target row sum from 1."""


def _check_probabilities(array, name):
    """Raise ValueError if `array` has values outside [0, 1] (NaN passes)."""
    # NaN compares False both ways, so it passes and propagates as documented.
    if np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(
            f"{name} must contain probabilities in [0, 1]; got values in "
            f"[{np.nanmin(array)}, {np.nanmax(array)}]"
        )


def _clipped(probabilities):
    return np.clip(probabilities, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)


class Loss:
    """Base class (contract) for losses.

    Template method: the public `value` and `gradient` validate and convert
    both arguments and then call the hooks, which contain only the
    mathematics:

    * ``_prepare_targets(y_true, y_pred)``: validates the targets (and any
      extra condition on the predictions) and returns the targets in the
      form the hooks below need. The default requires a real array with
      exactly the shape of ``y_pred``.
    * ``_value(y_true, y_pred)``: returns the loss (a NumPy scalar).
    * ``_gradient(y_true, y_pred)``: returns ``dL/dy_pred`` as a new array.

    The hooks run under ``np.errstate(invalid="ignore")``: an invalid
    operation can only come from NaN or infinite input (e.g. ``inf - inf``),
    and its NaN result already reports the problem.
    """

    def value(self, y_true, y_pred):
        """Return the loss, averaged as described in the module docstring.

        Args:
            y_true (array_like): Targets (shape depends on the loss).
            y_pred (array_like): Model outputs, shape ``(n_samples, n_outputs)``.

        Returns:
            float: The loss value.

        Raises:
            TypeError: If either argument does not contain real numbers.
            ValueError: If the shapes or values are invalid for this loss.
        """
        y_true, y_pred = self._validate(y_true, y_pred)
        with np.errstate(invalid="ignore"):
            return float(self._value(y_true, y_pred))

    def gradient(self, y_true, y_pred):
        """Return ``dL/dy_pred``, including the averaging factor.

        Args:
            y_true (array_like): Targets (shape depends on the loss).
            y_pred (array_like): Model outputs, shape ``(n_samples, n_outputs)``.

        Returns:
            np.ndarray: New float64 array with the shape of `y_pred`.

        Raises:
            TypeError: If either argument does not contain real numbers.
            ValueError: If the shapes or values are invalid for this loss.
        """
        y_true, y_pred = self._validate(y_true, y_pred)
        with np.errstate(invalid="ignore"):
            return self._gradient(y_true, y_pred)

    def _validate(self, y_true, y_pred):
        y_pred = as_float_array(y_pred, "y_pred")
        if y_pred.ndim != 2 or 0 in y_pred.shape:
            raise ValueError(
                "y_pred must be a non-empty 2-D array (n_samples, n_outputs), "
                f"got shape {y_pred.shape}"
            )
        return self._prepare_targets(y_true, y_pred), y_pred

    def _prepare_targets(self, y_true, y_pred):
        y_true = as_float_array(y_true, "y_true")
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true shape {y_true.shape} does not match y_pred shape {y_pred.shape}"
            )
        return y_true

    def _value(self, y_true, y_pred):
        raise NotImplementedError

    def _gradient(self, y_true, y_pred):
        raise NotImplementedError


class MSE(Loss):
    """Mean squared error ``L = (1/M) sum (p - y)^2`` over all M elements.

    Gradient: ``dL/dp = 2 (p - y) / M``.

    The standard regression loss: its minimizer over a constant prediction is
    the mean of the targets, and for a linear model it gives least squares.
    Large residuals dominate (they enter squared), which makes it sensitive
    to outliers; see `MAE` and `Huber`. Residuals above ~1.3e154 overflow,
    because their square exceeds the float64 range.
    """

    def _value(self, y_true, y_pred):
        residual = y_pred - y_true
        return np.sum(residual * residual) / residual.size

    def _gradient(self, y_true, y_pred):
        return 2.0 * (y_pred - y_true) / y_pred.size


class MAE(Loss):
    """Mean absolute error ``L = (1/M) sum |p - y|`` over all M elements.

    Gradient: ``dL/dp = sign(p - y) / M``. At ``p = y`` the derivative does
    not exist; the sub-gradient 0 is used (``np.sign(0) = 0``).

    Its minimizer over a constant prediction is the median of the targets,
    so outliers have a bounded influence (every element contributes a
    gradient of magnitude at most ``1/M``).
    """

    def _value(self, y_true, y_pred):
        return np.sum(np.abs(y_pred - y_true)) / y_pred.size

    def _gradient(self, y_true, y_pred):
        return np.sign(y_pred - y_true) / y_pred.size


class Huber(Loss):
    """Huber loss: quadratic for small residuals, linear for large ones.

    With ``r = p - y`` and threshold ``delta``, per element

        h(r) = r^2 / 2                     if |r| <= delta
        h(r) = delta (|r| - delta / 2)     otherwise

    and ``L = (1/M) sum h(r)``. The two pieces meet with equal value and
    slope at ``|r| = delta``, so h is continuously differentiable:
    ``h'(r) = clip(r, -delta, delta)`` and ``dL/dp = clip(r, -delta, delta) / M``.

    Branch-free evaluation: with ``q = min(|r|, delta)``,
    ``h = q (|r| - q / 2)``, which gives both pieces and never squares a
    large residual (no overflow where `MSE` would overflow).

    Note the scale: for small residuals Huber equals *half* the squared
    error, so ``Huber`` and ``MSE`` differ by a factor 2 there.

    Args:
        delta (float, optional): Positive, finite threshold. Default 1.0.

    Raises:
        TypeError: If `delta` is not a real number (e.g. a string or bool).
        ValueError: If `delta` is not positive and finite.
    """

    def __init__(self, delta=1.0):
        delta = finite_float(delta, "delta")
        if not delta > 0:
            raise ValueError(f"delta must be positive, got {delta}")
        self.delta = delta

    def _value(self, y_true, y_pred):
        absolute_residual = np.abs(y_pred - y_true)
        quadratic_part = np.minimum(absolute_residual, self.delta)
        per_element = quadratic_part * (absolute_residual - 0.5 * quadratic_part)
        return np.sum(per_element) / y_pred.size

    def _gradient(self, y_true, y_pred):
        return np.clip(y_pred - y_true, -self.delta, self.delta) / y_pred.size


class BinaryCrossentropy(Loss):
    """Binary cross-entropy (log loss) for probabilities, averaged over all M elements.

        L = -(1/M) sum [ y ln p + (1 - y) ln(1 - p) ]

    ``y_pred`` holds probabilities (e.g. the output of a `Sigmoid` layer),
    one independent binary problem per column. ``y_true`` may contain soft
    labels in [0, 1]; for a soft label the minimum over p is at ``p = y``
    and equals the binary entropy of y, not 0.

    Gradient: ``dL/dp = (1/M) (p - y) / (p (1 - p))``. Followed by a sigmoid
    (``dp/dz = p (1 - p)``) this gives ``dL/dz = (p - y) / M``.

    Numerics: p is clipped to ``[1e-12, 1 - 1e-12]`` (`PROBABILITY_CLIP`)
    before the logarithms and the division; ``ln(1 - p)`` is computed as
    ``log1p(-p)``. The gradient is the formula above evaluated at the
    *clipped* p, not the derivative of the clipping (which would be 0 and
    stop learning for a saturated sigmoid).

    Raises:
        ValueError: (from `value`/`gradient`) if ``y_true`` or ``y_pred``
            has values outside [0, 1].
    """

    def _prepare_targets(self, y_true, y_pred):
        y_true = super()._prepare_targets(y_true, y_pred)
        _check_probabilities(y_true, "y_true")
        _check_probabilities(y_pred, "y_pred")
        return y_true

    def _value(self, y_true, y_pred):
        p = _clipped(y_pred)
        log_likelihood = y_true * np.log(p) + (1.0 - y_true) * np.log1p(-p)
        return -np.sum(log_likelihood) / y_pred.size

    def _gradient(self, y_true, y_pred):
        p = _clipped(y_pred)
        return (p - y_true) / (p * (1.0 - p)) / y_pred.size


class CategoricalCrossentropy(Loss):
    """Cross-entropy between target distributions and predicted probabilities.

        L = -(1/N) sum_i sum_k y_ik ln p_ik

    ``y_pred`` holds one probability distribution per row (e.g. the output of
    a `Softmax` layer); ``y_true`` holds one target distribution per row:
    one-hot labels, or soft labels (non-negative, row sum 1).

    Gradient: ``dL/dp_ik = -y_ik / (N p_ik)``. Followed by a softmax the chain
    rule gives ``dL/dz_ij = (p_ij sum_k y_ik - y_ij) / N``, which is the
    familiar ``(p - y) / N`` only when every target row sums to 1. That is
    why the row sums are validated (tolerance `ROW_SUM_TOLERANCE`).

    Numerics: as `BinaryCrossentropy` (clipping to ``[1e-12, 1 - 1e-12]``;
    the gradient is evaluated at the clipped p). Terms with ``y_ik = 0``
    contribute exactly 0, because the clipped logarithm is finite.

    Raises:
        ValueError: (from `value`/`gradient`) if ``y_pred`` has values
            outside [0, 1], ``y_true`` has negative values, or a row of
            ``y_true`` does not sum to 1.
    """

    def _prepare_targets(self, y_true, y_pred):
        y_true = super()._prepare_targets(y_true, y_pred)
        _check_probabilities(y_pred, "y_pred")
        if np.any(y_true < 0.0):
            raise ValueError("y_true must not contain negative values")
        row_sums = np.sum(y_true, axis=1)
        if np.any(np.abs(row_sums - 1.0) > ROW_SUM_TOLERANCE):
            raise ValueError(
                "every row of y_true must sum to 1 (a one-hot or soft label); "
                f"got row sums in [{np.nanmin(row_sums)}, {np.nanmax(row_sums)}]"
            )
        return y_true

    def _value(self, y_true, y_pred):
        return -np.sum(y_true * np.log(_clipped(y_pred))) / y_pred.shape[0]

    def _gradient(self, y_true, y_pred):
        return -y_true / _clipped(y_pred) / y_pred.shape[0]


class SparseCategoricalCrossentropy(Loss):
    """`CategoricalCrossentropy` with integer class labels instead of one-hot rows.

        L = -(1/N) sum_i ln p_{i, c_i}

    where ``c_i`` is the label of sample i. Equal (value and gradient) to
    `CategoricalCrossentropy` with the one-hot encoding of the labels, but
    without building it.

    ``y_true`` has shape ``(n_samples,)`` and contains integers in
    ``[0, n_classes)``; floats with integral values (e.g. ``2.0``) are
    accepted, booleans are not.

    Gradient: 0 everywhere except ``dL/dp_{i, c_i} = -1 / (N p_{i, c_i})``
    (at the clipped probability). To match the one-hot version exactly, a
    NaN anywhere in ``y_pred`` makes the value NaN and the gradient NaN at
    that element, although only the label columns enter the formula.

    Raises:
        TypeError: (from `value`/`gradient`) if the labels are not integers
            or floats (e.g. booleans or strings).
        ValueError: (from `value`/`gradient`) if the labels are not 1-D, do
            not match the number of rows, are not whole numbers, or are out
            of range; or if ``y_pred`` has values outside [0, 1].
    """

    def _prepare_targets(self, y_true, y_pred):
        labels = np.asarray(y_true)
        if labels.dtype.kind not in "iuf":
            raise TypeError(f"labels must be integers, got an array of dtype {labels.dtype}")
        n_samples, n_classes = y_pred.shape
        if labels.shape != (n_samples,):
            raise ValueError(
                f"labels must have shape ({n_samples},) to match y_pred {y_pred.shape}, "
                f"got {labels.shape}"
            )
        if labels.dtype.kind == "f" and not np.all(np.isfinite(labels) & (labels == np.round(labels))):
            raise ValueError("labels must be whole numbers")
        if np.any((labels < 0) | (labels >= n_classes)):
            raise ValueError(f"labels must be in [0, {n_classes}), got values in "
                             f"[{labels.min()}, {labels.max()}]")
        _check_probabilities(y_pred, "y_pred")
        return labels.astype(np.intp)

    def _value(self, labels, y_pred):
        if np.isnan(y_pred).any():
            return np.nan
        label_probabilities = y_pred[np.arange(len(labels)), labels]
        return -np.sum(np.log(_clipped(label_probabilities))) / len(labels)

    def _gradient(self, labels, y_pred):
        rows = np.arange(len(labels))
        gradient = np.zeros_like(y_pred)
        gradient[rows, labels] = -1.0 / _clipped(y_pred[rows, labels]) / len(labels)
        gradient[np.isnan(y_pred)] = np.nan
        return gradient


class BinaryHinge(Loss):
    """Hinge loss for binary classification with raw scores, averaged over all M elements.

        L = (1/M) sum max(0, 1 - y s)

    ``y_pred`` holds scores s (any real numbers, no sigmoid). Labels may be
    given as {-1, 1} or as {0, 1}; 0 is treated as -1. Mixing -1 and 0 in
    one call is ambiguous and raises.

    A sample with margin ``y s >= 1`` is classified correctly with enough
    margin and contributes nothing. Gradient: ``-y / M`` where
    ``1 - y s > 0``, else 0 (the sub-gradient 0 is used at ``y s = 1``).

    Raises:
        ValueError: (from `value`/`gradient`) if a label is not -1, 0 or 1,
            or if both -1 and 0 occur.
    """

    def _prepare_targets(self, y_true, y_pred):
        y_true = super()._prepare_targets(y_true, y_pred)
        if not np.all((y_true == -1.0) | (y_true == 0.0) | (y_true == 1.0)):
            raise ValueError("binary hinge labels must be in {-1, 1} or {0, 1}")
        if np.any(y_true == -1.0) and np.any(y_true == 0.0):
            raise ValueError("binary hinge labels mix -1 and 0; use either {-1, 1} or {0, 1}")
        return np.where(y_true == 0.0, -1.0, y_true)

    def _value(self, y_true, y_pred):
        return np.sum(np.maximum(0.0, 1.0 - y_true * y_pred)) / y_pred.size

    def _gradient(self, y_true, y_pred):
        # heaviside(v, 0) is 1 for v > 0, 0 for v <= 0 and NaN for NaN.
        violated = np.heaviside(1.0 - y_true * y_pred, 0.0)
        return -y_true * violated / y_pred.size


class CategoricalHinge(Loss):
    """Multi-class hinge loss (Crammer-Singer) with raw scores.

    For a sample with true class t and scores s,

        l = max(0, 1 + max_{j != t} s_j - s_t)

    and ``L = (1/N) sum l``: the true class must beat the *hardest* other
    class by a margin of 1. ``y_true`` must be one-hot (exactly one 1 per
    row, zeros elsewhere) and there must be at least two classes.

    Gradient (where the margin is violated, ``l > 0``): ``+1/N`` at the
    hardest other class ``j*``, ``-1/N`` at the true class, 0 elsewhere.
    Only these two scores move. At ``l = 0`` exactly, the sub-gradient 0 is
    used. Ties for the hardest class go to the lowest index.

    Numerics: the true score is read by indexing, not as ``sum(y * s)``,
    because ``0 * inf = NaN`` would poison a row with an infinite score in
    another class. The true class is excluded from the maximum by setting
    its score to ``-inf`` in a copy.

    Raises:
        ValueError: (from `value`/`gradient`) if ``y_true`` is not one-hot
            or there are fewer than two classes.
    """

    def _prepare_targets(self, y_true, y_pred):
        y_true = super()._prepare_targets(y_true, y_pred)
        if y_pred.shape[1] < 2:
            raise ValueError("CategoricalHinge needs at least 2 classes")
        is_binary = np.all((y_true == 0.0) | (y_true == 1.0))
        if not (is_binary and np.all(np.sum(y_true, axis=1) == 1.0)):
            raise ValueError("y_true must be one-hot: exactly one 1 per row, zeros elsewhere")
        return np.argmax(y_true, axis=1)

    @staticmethod
    def _margins(true_classes, scores):
        """Return (row indices, hardest other class, margin 1 + s_j* - s_t)."""
        rows = np.arange(len(true_classes))
        other_scores = scores.copy()
        other_scores[rows, true_classes] = -np.inf
        hardest_other = np.argmax(other_scores, axis=1)
        margin = 1.0 + other_scores[rows, hardest_other] - scores[rows, true_classes]
        return rows, hardest_other, margin

    def _value(self, true_classes, y_pred):
        _, _, margin = self._margins(true_classes, y_pred)
        return np.sum(np.maximum(0.0, margin)) / len(true_classes)

    def _gradient(self, true_classes, y_pred):
        rows, hardest_other, margin = self._margins(true_classes, y_pred)
        violated = np.heaviside(margin, 0.0) / len(true_classes)
        gradient = np.zeros_like(y_pred)
        gradient[rows, hardest_other] += violated
        gradient[rows, true_classes] -= violated
        return gradient
