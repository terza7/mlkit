"""Weight initializers: the starting values of a layer's parameters.

An initializer is a callable object:

    weights = HeNormal()((fan_in, fan_out), random_generator)

It returns a *new* float64 array of the requested 2-D shape
``(fan_in, fan_out)`` (the shape of a `Dense` weight matrix: inputs times
outputs). All randomness comes from the `np.random.Generator` passed in; the
global NumPy random state is never touched, so the same generator seed always
gives the same weights.

Why the scale matters
---------------------
For ``z = x W`` with independent zero-mean weights of variance ``s^2`` and
inputs with second moment ``q``, ``Var(z_j) = fan_in * s^2 * q``. If
``fan_in * s^2`` is above 1 the signal grows layer after layer, if below 1 it
shrinks, exponentially in the depth. The variance-scaling initializers choose
``s^2`` so that the factor is 1:

=============  =========================  ==================================
Initializer    Variance ``s^2``           Keeps constant
=============  =========================  ==================================
LeCun          ``1 / fan_in``             forward variance (linear, SELU)
He / Kaiming   ``2 / fan_in``             forward variance through ReLU
Glorot/Xavier  ``2 / (fan_in + fan_out)`` compromise forward/backward
=============  =========================  ==================================

Each comes as ``...Normal`` (zero-mean normal, not truncated) and
``...Uniform`` (uniform on ``[-a, a)`` with ``a = sqrt(3 s^2)``, which has
variance ``a^2 / 3 = s^2``).

Biases are usually initialized with `Zeros`.

Math and derivations: docs/chapters/initializers.tex.
"""

import math
import numbers

import numpy as np

from mlkit._validation import finite_float


def _check_shape(shape):
    """Return `shape` as a tuple of two positive Python ints, or raise ValueError.

    Any malformed shape is a ValueError: not a sequence, a length other than
    2, or entries that are not positive integers (booleans and floats such as
    ``3.0`` included, because ``True`` and ``3.0`` are not dimensions).
    """
    try:
        dimensions = tuple(shape)
    except TypeError:
        raise ValueError(f"shape must be a tuple (fan_in, fan_out), got {shape!r}") from None
    if len(dimensions) != 2 or not all(
        isinstance(d, numbers.Integral) and not isinstance(d, (bool, np.bool_)) and d > 0
        for d in dimensions
    ):
        raise ValueError(f"shape must be two positive integers (fan_in, fan_out), got {shape!r}")
    return tuple(int(d) for d in dimensions)


class Initializer:
    """Base class (contract) for initializers.

    Template method: `__call__` validates the shape and the generator, calls
    the hook ``_generate(shape, random_generator)`` and checks that it
    returned an array of exactly that shape. Subclasses implement only
    ``_generate``, which receives a validated tuple of two positive ints and
    an ``np.random.Generator``.
    """

    def __call__(self, shape, random_generator):
        """Return a new float64 array of the given shape.

        Args:
            shape (tuple[int, int]): ``(fan_in, fan_out)``, two positive
                integers.
            random_generator (np.random.Generator): Source of all randomness,
                e.g. ``np.random.default_rng(0)``. Advanced by the call (not
                by `Zeros`).

        Returns:
            np.ndarray: New, writable float64 array of shape `shape`.

        Raises:
            ValueError: If `shape` is not two positive integers.
            TypeError: If `random_generator` is not an ``np.random.Generator``
                (e.g. an int seed, ``None`` or a legacy ``RandomState``).
        """
        shape = _check_shape(shape)
        if not isinstance(random_generator, np.random.Generator):
            raise TypeError(
                "random_generator must be a np.random.Generator (e.g. np.random.default_rng(0)), "
                f"got {type(random_generator).__name__}"
            )
        values = np.asarray(self._generate(shape, random_generator), dtype=np.float64)
        if values.shape != shape:
            raise ValueError(f"{type(self).__name__} produced shape {values.shape}, expected {shape}")
        return values

    def _generate(self, shape, random_generator):
        raise NotImplementedError


class Zeros(Initializer):
    """All zeros. The usual choice for biases.

    Never use it for the weights of hidden layers: with equal weights every
    unit of a layer computes the same output and receives the same gradient,
    so the units stay identical forever (the symmetry is never broken).
    The generator is validated but not used.
    """

    def _generate(self, shape, random_generator):
        return np.zeros(shape)


class RandomNormal(Initializer):
    """Normal distribution with a fixed mean and standard deviation.

    The standard deviation does not adapt to the layer size; prefer the
    variance-scaling initializers for weights.

    Args:
        mean (float, optional): Finite mean. Default 0.0.
        std (float, optional): Positive, finite standard deviation.
            Default 0.05.

    Raises:
        TypeError: If an argument is not a real number (e.g. a string or bool).
        ValueError: If an argument is not finite or `std` is not positive.
    """

    def __init__(self, mean=0.0, std=0.05):
        self.mean = finite_float(mean, "mean")
        self.std = finite_float(std, "std")
        if not self.std > 0:
            raise ValueError(f"std must be positive, got {self.std}")

    def _generate(self, shape, random_generator):
        return random_generator.normal(self.mean, self.std, size=shape)


class RandomUniform(Initializer):
    """Uniform distribution on ``[low, high)``.

    Args:
        low (float, optional): Finite lower bound. Default -0.05.
        high (float, optional): Finite upper bound, greater than `low`, with a
            finite width ``high - low``. Default 0.05.

    Raises:
        TypeError: If a bound is not a real number (e.g. a string or bool).
        ValueError: If a bound is not finite, ``high <= low``, or the width
            ``high - low`` exceeds the float64 range.
    """

    def __init__(self, low=-0.05, high=0.05):
        self.low = finite_float(low, "low")
        self.high = finite_float(high, "high")
        if not self.high > self.low:
            raise ValueError(f"high must be greater than low, got low={self.low}, high={self.high}")
        if not math.isfinite(self.high - self.low):
            raise ValueError("high - low must be finite")

    def _generate(self, shape, random_generator):
        return random_generator.uniform(self.low, self.high, size=shape)


class VarianceScaling(Initializer):
    """Zero-mean weights whose variance depends on the layer size.

    Subclasses set ``_distribution`` (``"normal"`` or ``"uniform"``) and
    implement ``_variance(fan_in, fan_out)``. For ``"normal"`` the weights
    are drawn from ``N(0, variance)`` (not truncated); for ``"uniform"`` from
    ``U[-a, a)`` with ``a = sqrt(3 variance)``, whose variance is
    ``a^2 / 3 = variance``.

    Raises:
        ValueError: (from the call) if a subclass sets an unknown
            ``_distribution``.
    """

    _distribution = None

    def _variance(self, fan_in, fan_out):
        raise NotImplementedError

    def _generate(self, shape, random_generator):
        variance = self._variance(*shape)
        if self._distribution == "normal":
            return random_generator.normal(0.0, math.sqrt(variance), size=shape)
        if self._distribution == "uniform":
            limit = math.sqrt(3.0 * variance)
            return random_generator.uniform(-limit, limit, size=shape)
        raise ValueError(f"unknown distribution {self._distribution!r}; use 'normal' or 'uniform'")


class _LeCun(VarianceScaling):
    def _variance(self, fan_in, fan_out):
        return 1.0 / fan_in


class _He(VarianceScaling):
    def _variance(self, fan_in, fan_out):
        return 2.0 / fan_in


class _Glorot(VarianceScaling):
    def _variance(self, fan_in, fan_out):
        return 2.0 / (fan_in + fan_out)


class LeCunNormal(_LeCun):
    """``N(0, 1 / fan_in)``. Keeps the forward variance of a linear layer; required by `SELU`."""

    _distribution = "normal"


class LeCunUniform(_LeCun):
    """``U[-a, a)`` with ``a = sqrt(3 / fan_in)`` (variance ``1 / fan_in``)."""

    _distribution = "uniform"


class HeNormal(_He):
    """``N(0, 2 / fan_in)``. For the ReLU family: ReLU halves the second moment, the 2 restores it."""

    _distribution = "normal"


class HeUniform(_He):
    """``U[-a, a)`` with ``a = sqrt(6 / fan_in)`` (variance ``2 / fan_in``)."""

    _distribution = "uniform"


class GlorotNormal(_Glorot):
    """``N(0, 2 / (fan_in + fan_out))``. For sigmoid, tanh and softmax layers."""

    _distribution = "normal"


class GlorotUniform(_Glorot):
    """``U[-a, a)`` with ``a = sqrt(6 / (fan_in + fan_out))``. The default for `Dense` weights."""

    _distribution = "uniform"


XavierNormal = GlorotNormal      # the same initializers under their other common names
XavierUniform = GlorotUniform
KaimingNormal = HeNormal
KaimingUniform = HeUniform
