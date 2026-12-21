"""Validation helpers shared by several mlkit modules (private).

* `finite_float`: hyperparameters, checked once in the constructor, so that
  a bad value fails immediately with a clear message instead of producing NaN
  deep inside training.
* `positive_int`: sizes such as the number of inputs of a layer.
* `as_float_array`: array arguments (inputs, targets, gradients), converted
  to float64 after rejecting data that are not real numbers.
* `class_labels`: integer class labels such as 0..9 for digits.
"""

import numbers

import numpy as np


_REAL_DTYPE_KINDS = "biuf"  # NumPy dtype kinds: bool, signed int, unsigned int, float


def finite_float(value, name):
    """Return `value` as a Python float, or raise if it is not a finite real number.

    Accepted: Python and NumPy integers and floats. Rejected:

    * ``bool``: although ``True`` is the integer 1 in Python, passing it
      for a numeric hyperparameter is almost certainly a mistake;
    * strings: ``float("0.5")`` would silently accept ``"0.5"``;
    * NaN and +-infinity: they turn into NaN later (``inf * 0 = NaN``);
    * integers too large for a float (e.g. ``10**400``), for the same reason.

    Range checks (e.g. "positive", "in [0, 1]") are left to the caller,
    because they differ between hyperparameters.

    Args:
        value (numbers.Real): Hyperparameter to check.
        name (str): Parameter name used in error messages.

    Returns:
        float: ``float(value)``.

    Raises:
        TypeError: If `value` is not a real number, or is a bool.
        ValueError: If `value` is NaN, infinite or too large for a float.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got an integer too large for a float") from None
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def positive_int(value, name):
    """Return `value` as a Python int, or raise if it is not a positive integer.

    Accepted: Python and NumPy integers greater than 0. Rejected:

    * ``bool``: ``True`` is the integer 1 in Python, but never meant as a size;
    * floats, even whole ones such as ``3.0``: a size computed as a float
      (e.g. ``n / 2``) usually hides a mistake, so it must be converted
      explicitly;
    * strings, ``None`` and other non-integers.

    Args:
        value (numbers.Integral): Size to check.
        name (str): Parameter name used in error messages.

    Returns:
        int: ``int(value)``.

    Raises:
        TypeError: If `value` is not an integer, or is a bool.
        ValueError: If `value` is 0 or negative.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def as_float_array(array, name=None):
    """Convert to a float64 ndarray (no copy if it already is one).

    Only boolean, integer and floating-point data are accepted. NumPy itself
    would silently turn the string ``"1.5"`` into 1.5 and ``None`` into NaN,
    and complex numbers have no meaningful place in a real-valued model.

    The result may be the argument itself (a float64 ndarray is returned
    unchanged), so callers must not modify it in place.

    Args:
        array (array_like): Data to convert (any shape).
        name (str, optional): Argument name used in the error message.

    Returns:
        np.ndarray: float64 array with the shape of `array`.

    Raises:
        TypeError: If the data are strings, objects (e.g. ``None``), complex
            numbers or any other non-real type.
        ValueError: (from NumPy) for ragged nested lists.
    """
    array = np.asarray(array)
    if array.dtype.kind not in _REAL_DTYPE_KINDS:
        target = f" for {name}" if name else ""
        raise TypeError(f"expected real numbers{target}, got an array of dtype {array.dtype}")
    return array.astype(np.float64, copy=False)


def class_labels(labels, n_classes, name="labels"):
    """Return class labels as an ``np.intp`` array of shape (N,), or raise.

    Used by `mlkit.data.one_hot` and later by the metrics. The rules are the
    same as in ``SparseCategoricalCrossentropy._prepare_targets``
    (losses.py), so one function checks labels everywhere.

    Args:
        labels (array_like): Class indices, shape (N,). Integers, or floats
            that are whole numbers (e.g. 3.0). N = 0 is allowed.
        n_classes (int or None): Number of classes K; checked with
            `positive_int`. None means no upper bound: the labels must then
            only be non-negative (used when K is not known, e.g. by
            `mlkit.metrics.accuracy` on two label arrays).
        name (str, optional): Argument name used in error messages.

    Returns:
        np.ndarray: New ``np.intp`` array of shape (N,) with values in
        [0, K), or only >= 0 if `n_classes` is None.

    Raises:
        TypeError: If `n_classes` is not an integer, or `labels` are not
            numbers (dtype kind not in "iuf": bools, strings, complex and
            objects are rejected).
        ValueError: If `n_classes` is not positive, `labels` is not 1-D,
            contains a value that is not a whole number (1.5, NaN, inf), a
            value outside [0, n_classes), or (with `n_classes` None) a
            negative value.
    """
    if n_classes is not None:
        n_classes = positive_int(n_classes, "n_classes")
    labels = np.asarray(labels)
    # Bools are rejected on purpose: True/False are not class indices.
    if labels.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be integers, got an array of dtype {labels.dtype}")
    if labels.ndim != 1:
        raise ValueError(f"{name} must have shape (N,), got {labels.shape}")
    if labels.dtype.kind == "f" and not np.all(np.isfinite(labels) & (labels == np.round(labels))):
        raise ValueError(f"{name} must be whole numbers")
    # np.any of an empty array is False, so N = 0 passes; min/max are only
    # evaluated (for the message) when there are values. Without n_classes
    # only the lower bound can be checked.
    if n_classes is None:
        if np.any(labels < 0):
            raise ValueError(
                f"{name} must be non-negative, got values in [{labels.min()}, {labels.max()}]"
            )
    elif np.any((labels < 0) | (labels >= n_classes)):
        raise ValueError(
            f"{name} must be in [0, {n_classes}), got values in [{labels.min()}, {labels.max()}]"
        )
    return labels.astype(np.intp)
