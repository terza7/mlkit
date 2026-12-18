"""Validation helpers for hyperparameters, shared by several mlkit modules (private).

Hyperparameters are checked once, in the constructor, so that a bad value
fails immediately with a clear message instead of producing NaN deep inside
training.
"""

import numbers

import numpy as np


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
