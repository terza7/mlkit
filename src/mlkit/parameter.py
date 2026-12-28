"""Trainable parameter: a value and the gradient of the loss with respect to it.

A layer owns its parameters (for `Dense`: the weights ``W`` and the bias
``b``); backpropagation writes their gradients; an optimizer reads both and
assigns new values. `Parameter` is the object these three share:

    weights = Parameter(np.zeros((3, 2)), "weights")
    weights.grad = X.T @ G                              # written by backward
    weights.value = weights.value - 0.1 * weights.grad  # an SGD step

Design
------
* **Owned copies.** The constructor and both setters store a private float64
  copy, so later changes to the caller's array cannot reach the parameter.
* **Read-only storage.** The stored arrays are read-only. Reading is free (no
  copy per access), and an accidental in-place update such as
  ``p.value -= step`` or ``p.grad[0] = 0`` raises ValueError instead of
  silently bypassing the checks. Updates must assign a new array, which goes
  through the setter.
* **Fixed shape.** The shape is fixed at construction. Both setters require
  exactly that shape, without broadcasting: a bias gradient of shape
  ``(n_samples, n_out)`` instead of ``(n_out,)`` (a forgotten sum over the
  batch) raises instead of turning the bias into a matrix at the next update.
* **``grad is None``** means "no gradient yet" (before the first backward
  pass), so an optimizer can detect an update before backpropagation.
* **Identity.** Parameters compare and hash by identity, so an optimizer can
  keep per-parameter state in a dict keyed by the `Parameter` objects.
* ``__slots__`` makes a typo such as ``p.gard = g`` an AttributeError instead
  of a silently ignored new attribute.

Math and design notes: docs/chapters/parameter.tex.
"""

import numpy as np

from mlkit._validation import as_float_array


def _read_only_copy(array):
    copy = np.array(array, dtype=np.float64, order="C")  # always a new C-ordered array
    copy.flags.writeable = False
    return copy


class Parameter:
    """A named, fixed-shape float64 array with an optional gradient.

    Args:
        value (array_like): Initial value: real numbers, any shape with at
            least one element (0-d is allowed). Copied.
        name (str): Non-empty name, e.g. ``"weights"``; used in error
            messages and, later, as the key when saving a model.
        regularizer (optional): Penalty on the value, an object with
            ``value(weights)`` and ``gradient(weights)``, e.g.
            `mlkit.regularizers.L2`. Only stored here; `fit` applies it.
            Default None: no penalty.

    Attributes:
        name (str): The name (read-only).
        value (np.ndarray): Read-only float64 array. Assign a new array of the
            same shape to update it.
        grad (np.ndarray or None): Read-only float64 array of the same shape,
            or None before a gradient has been set. May be reset to None.
        shape (tuple[int, ...]): The fixed shape (read-only).
        regularizer: As given (read-only).

    Raises:
        TypeError: If `value` does not contain real numbers, `name` is not
            a string, or `regularizer` lacks the two methods.
        ValueError: If `value` is empty or ragged, or `name` is empty.
    """

    __slots__ = ("_name", "_value", "_grad", "_regularizer")

    def __init__(self, value, name, regularizer=None):
        if not isinstance(name, str):
            raise TypeError(f"name must be a string, got {type(name).__name__}")
        if not name:
            raise ValueError("name must not be empty")
        value = as_float_array(value, "value")
        if value.size == 0:
            raise ValueError(f"parameter {name!r} must not be empty, got shape {value.shape}")
        # A class (L2 instead of L2(1e-4)) has the methods too, but no strength.
        if regularizer is not None and (isinstance(regularizer, type) or not all(
                callable(getattr(regularizer, method, None)) for method in ("value", "gradient"))):
            raise TypeError(f"regularizer must be None or an object such as L2(1e-4), got {regularizer!r}")
        self._name = name
        self._regularizer = regularizer
        self._value = _read_only_copy(value)
        self._grad = None

    @property
    def name(self):
        """str: The parameter's name."""
        return self._name

    @property
    def regularizer(self):
        """The penalty on `value`, or None."""
        return self._regularizer

    @property
    def shape(self):
        """tuple[int, ...]: The fixed shape of `value` and `grad`."""
        return self._value.shape

    @property
    def value(self):
        """np.ndarray: The current value (read-only float64 array).

        Setting it stores a float64 copy. The new value must have exactly
        the parameter's shape (TypeError for non-real data, ValueError for any
        other shape).
        """
        return self._value

    @value.setter
    def value(self, new_value):
        self._value = self._checked_copy(new_value, "value")

    @property
    def grad(self):
        """np.ndarray or None: Gradient of the loss with respect to `value`.

        None until set. Setting an array stores a read-only float64 copy of
        exactly the parameter's shape; setting None clears it.
        """
        return self._grad

    @grad.setter
    def grad(self, new_grad):
        self._grad = None if new_grad is None else self._checked_copy(new_grad, "grad")

    # For the library's own code: like the setters, but an array the caller has
    # just created and will not use again is stored itself instead of a copy.
    def _take_value(self, array):
        self._value = self._owned(array, "value")

    def _take_grad(self, array):
        self._grad = self._owned(array, "grad")

    def _owned(self, array, what):
        """`array` itself, made read-only, if it can be stored as it is; else a checked copy."""
        if (type(array) is np.ndarray and array.dtype == np.float64 and array.shape == self._value.shape
                and array.flags.owndata and array.flags.c_contiguous):
            array.flags.writeable = False
            return array
        return self._checked_copy(array, what)

    def _checked_copy(self, array, what):
        array = as_float_array(array, f"{self._name}.{what}")
        if array.shape != self._value.shape:
            raise ValueError(
                f"{self._name}.{what} must have shape {self._value.shape}, got {array.shape}"
            )
        return _read_only_copy(array)

    def __repr__(self):
        grad = "None" if self._grad is None else "set"
        return f"Parameter(name={self._name!r}, shape={self.shape}, grad={grad})"
