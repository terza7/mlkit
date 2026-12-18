"""Activation functions with hand-written forward and backward passes.

An activation is a layer without trainable parameters. In an MLP every
``Dense`` layer is followed by one: ``[Dense, ReLU, Dense, Softmax]``.

Conventions
-----------
* ``forward(x)`` returns ``y = f(x)`` and caches what ``backward`` needs.
* ``backward(g)`` receives ``g = dL/dy`` and returns ``dL/dx``. For an
  element-wise activation the chain rule gives ``dL/dx_i = g_i * f'(x_i)``,
  i.e. ``g * f'(x)`` element by element.
* ``backward`` refers to the most recent ``forward`` call.
* Everything is computed in float64.
* No method modifies its arguments in place. In return, callers must not
  modify in place (a) arrays returned by ``forward`` or ``backward`` and
  (b) the array passed to ``forward`` until the matching ``backward`` is
  done: activations may cache these arrays by reference instead of copying.
* Valid input never triggers a RuntimeWarning (overflow, invalid value),
  even for extreme values such as +-1e300; the test suite turns every
  warning into an error. The only exception is a result that truly exceeds
  the float64 range (`SELU` for x > ~1.71e308). NaN input propagates
  silently to the affected elements.
* ``np.where(condition, a, b)`` evaluates *both* ``a`` and ``b`` for every
  element. A branch that is discarded can still overflow and warn, which is
  why several activations evaluate exponentials on ``np.minimum(x, 0)``.

Adding an activation: subclass `Activation` and implement `_forward` and
`_backward`. The public `forward` and `backward` (inherited) do the
validation, so subclasses contain only the mathematics.

Math and derivations: docs/chapters/activations.tex.
"""

import numpy as np

from mlkit._validation import finite_float


_NUMERIC_KINDS = "biuf"  # NumPy dtype kinds: bool, signed int, unsigned int, float


def _as_float_array(array):
    """Convert to a float64 ndarray (no copy if it already is one).

    Only boolean, integer and floating-point data are accepted. NumPy itself
    would silently turn the string ``"1.5"`` into 1.5 and ``None`` into NaN,
    and complex numbers have no meaningful real-valued activation.

    Raises:
        TypeError: If the data are strings, objects (e.g. ``None``), complex
            numbers or any other non-real type.
        ValueError: (from NumPy) for ragged nested lists.
    """
    array = np.asarray(array)
    if array.dtype.kind not in _NUMERIC_KINDS:
        raise TypeError(f"expected real numbers, got an array of dtype {array.dtype}")
    return array.astype(np.float64, copy=False)


def stable_sigmoid(input_array):
    """Numerically stable logistic function ``sigmoid(x) = 1 / (1 + e^-x)``.

    Shared by `Sigmoid`, `Softplus` (its derivative), `Swish` and `GELU`.

    The textbook formula overflows: for x = -1000, ``e^-x = e^1000`` is inf
    and NumPy emits a RuntimeWarning. Writing ``e = exp(-|x|)``, which lies
    in (0, 1] and never overflows, the function equals

        1 / (1 + e)    for x >= 0
        e / (1 + e)    for x <  0     (multiply 1 / (1 + e^-x) by e^x / e^x)

    Both branches are safe to evaluate everywhere (``1 + e`` lies in (1, 2]),
    so ``np.where`` is fine here. Underflow of ``e`` to 0 for large |x| is
    harmless and gives exactly 1 or 0.

    Args:
        input_array (array_like): Any shape.

    Returns:
        np.ndarray: float64 values in [0, 1] with the shape of the input.
        NaN inputs give NaN outputs, without a warning.
    """
    x = _as_float_array(input_array)
    exp_of_negative_abs = np.exp(-np.abs(x))
    denominator = 1.0 + exp_of_negative_abs
    return np.where(x >= 0, 1.0 / denominator, exp_of_negative_abs / denominator)


class Activation:
    """Base class (contract) for activation functions.

    Template method: the public `forward` and `backward` do the checks every
    activation needs and then call the hooks `_forward` and `_backward`,
    which subclasses implement. The checks are:

    * conversion of every input to float64;
    * ``backward`` only after a successful ``forward`` (RuntimeError);
    * an upstream gradient whose shape equals the forward input's shape
      exactly (ValueError). NumPy would otherwise broadcast, e.g., a (3,)
      gradient against a (3, 1) input into (3, 3) and return a wrong result
      without any error.

    Subclasses implement:

    * ``_forward(input_array, training)``: receives a float64 array, returns
      ``f(x)`` as a new array and stores in attributes of ``self`` whatever
      ``_backward`` needs.
    * ``_backward(upstream_grad)``: receives a float64 array already checked
      to have the shape of the last forward input, returns ``dL/dx``.
    """

    _input_shape = None  # shape of the last successful forward input

    def forward(self, input_array, training=False):
        """Compute ``y = f(x)`` and cache what `backward` needs.

        Args:
            input_array (array_like): Pre-activation values ``x``.
            training (bool, optional): True during training. Ignored by every
                activation in this module; part of the layer protocol because
                layers such as dropout behave differently while training.

        Returns:
            np.ndarray: float64 array ``f(x)``.

        Raises:
            TypeError: If `input_array` does not contain real numbers.
        """
        input_array = _as_float_array(input_array)
        output = self._forward(input_array, training)
        # Set only after _forward succeeded, so a failed forward (e.g. a
        # Softmax shape error) cannot leave a half-updated cache behind.
        self._input_shape = input_array.shape
        return output

    def backward(self, upstream_grad):
        """Propagate the gradient through the activation (chain rule).

        Args:
            upstream_grad (array_like): ``g = dL/dy``, with exactly the shape
                of the last forward input.

        Returns:
            np.ndarray: ``dL/dx``, same shape. May be the same object as
            `upstream_grad` (e.g. for `Linear`), so do not modify it in place.

        Raises:
            RuntimeError: If called before `forward`.
            TypeError: If `upstream_grad` does not contain real numbers.
            ValueError: If `upstream_grad` has a different shape.
        """
        if self._input_shape is None:
            raise RuntimeError("backward() called before forward()")
        upstream_grad = _as_float_array(upstream_grad)
        if upstream_grad.shape != self._input_shape:
            raise ValueError(
                f"upstream_grad shape {upstream_grad.shape} does not match "
                f"forward input shape {self._input_shape}"
            )
        return self._backward(upstream_grad)

    def _forward(self, input_array, training):
        raise NotImplementedError

    def _backward(self, upstream_grad):
        raise NotImplementedError


class Linear(Activation):
    """Identity: ``f(x) = x``, ``f'(x) = 1``. Range: all reals.

    Used as the output "activation" of a regression network.
    """

    def _forward(self, input_array, training):
        # Copy, so the output never shares memory with the caller's input.
        return input_array.copy()

    def _backward(self, upstream_grad):
        # Not copied on purpose: gradients are only read and passed on.
        return upstream_grad


class Sigmoid(Activation):
    """Logistic sigmoid ``f(x) = 1 / (1 + e^-x)``, range (0, 1).

    Derivative: ``f'(x) = f(x) (1 - f(x))``, so ``backward`` needs only the
    cached *output*. Maximum derivative 0.25 at x = 0; for large |x| the
    function saturates and the gradient vanishes.

    Identities (useful in tests): ``f(-x) = 1 - f(x)``,
    ``tanh(x) = 2 f(2x) - 1``.
    """

    def _forward(self, input_array, training):
        self._cached_output = stable_sigmoid(input_array)
        return self._cached_output

    def _backward(self, upstream_grad):
        return upstream_grad * self._cached_output * (1.0 - self._cached_output)


class Tanh(Activation):
    """Hyperbolic tangent, range (-1, 1), odd and zero-centered.

    Derivative: ``f'(x) = 1 - tanh(x)^2``, expressed through the cached
    output like `Sigmoid` (maximum 1 at x = 0). ``np.tanh`` is already
    numerically stable: it saturates to exactly +-1 without overflow.
    """

    def _forward(self, input_array, training):
        self._cached_output = np.tanh(input_array)
        return self._cached_output

    def _backward(self, upstream_grad):
        return upstream_grad * (1.0 - self._cached_output ** 2)


class ReLU(Activation):
    """Rectified linear unit ``f(x) = max(0, x)``.

    Derivative: 1 for x > 0, 0 for x < 0. At the kink x = 0 the derivative
    does not exist; the convention ``f'(0) = 0`` is used. Only the boolean
    mask ``x > 0`` is cached (multiplying by a bool array treats True as 1
    and False as 0). ``np.maximum`` propagates NaN.
    """

    def _forward(self, input_array, training):
        self._is_positive = input_array > 0
        return np.maximum(0.0, input_array)

    def _backward(self, upstream_grad):
        return upstream_grad * self._is_positive


class LeakyReLU(Activation):
    """Leaky ReLU: ``f(x) = x`` for x > 0, ``alpha * x`` otherwise.

    Derivative: 1 for x > 0, ``alpha`` otherwise (convention ``f'(0) = alpha``).
    The non-zero slope keeps "dead" units (always negative input) trainable.

    Args:
        alpha (float, optional): Slope for x <= 0, in [0, 1]. Default 0.01.
            ``alpha = 0`` gives ReLU and ``alpha = 1`` the identity. Values
            above 1 are not a "leaky" ReLU, and ``alpha * x`` could overflow.

    Raises:
        TypeError: If `alpha` is not a real number (e.g. a string or bool).
        ValueError: If `alpha` is NaN, infinite or outside [0, 1].
    """

    def __init__(self, alpha=0.01):
        alpha = finite_float(alpha, "alpha")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha

    def _forward(self, input_array, training):
        self._is_positive = input_array > 0
        return np.where(self._is_positive, input_array, self.alpha * input_array)

    def _backward(self, upstream_grad):
        return upstream_grad * np.where(self._is_positive, 1.0, self.alpha)


class ELU(Activation):
    """Exponential linear unit.

    ``f(x) = x`` for x > 0, ``alpha (e^x - 1)`` otherwise; range ``(-alpha, inf)``.
    Derivative: 1 for x > 0, ``alpha e^x`` otherwise (at x = 0 the left
    derivative ``alpha`` is used; for ``alpha = 1`` f is C^1 there).

    Numerics:

    * ``e^x - 1`` cancels catastrophically for small negative x
      (e.g. x = -1e-10); ``np.expm1`` computes it accurately.
    * ``np.where`` evaluates both branches, so ``e^x`` would overflow for
      large positive x even though that branch is discarded. The exponential
      is therefore evaluated on ``np.minimum(x, 0)``.
    * The derivative of ``alpha (e^x - 1)`` is ``alpha e^x``: ``np.exp``, not
      ``np.expm1``, in ``backward``.

    Args:
        alpha (float, optional): Positive, finite saturation value for large
            negative x. Default 1.0.

    Raises:
        TypeError: If `alpha` is not a real number (e.g. a string or bool).
        ValueError: If `alpha` is not positive and finite. (``alpha = inf``
            would give ``inf * expm1(0) = inf * 0 = NaN`` and a RuntimeWarning
            in the discarded branch.)
    """

    def __init__(self, alpha=1.0):
        alpha = finite_float(alpha, "alpha")
        if not alpha > 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.alpha = alpha

    def _forward(self, input_array, training):
        self._cached_input = input_array
        negative_part = self.alpha * np.expm1(np.minimum(input_array, 0.0))
        return np.where(input_array > 0, input_array, negative_part)

    def _backward(self, upstream_grad):
        negative_derivative = self.alpha * np.exp(np.minimum(self._cached_input, 0.0))
        return upstream_grad * np.where(self._cached_input > 0, 1.0, negative_derivative)


class SELU(Activation):
    """Scaled ELU: ``f(x) = SCALE * x`` for x > 0, ``SCALE * ALPHA (e^x - 1)`` otherwise.

    With the fixed constants below the mean and variance of the activations
    are driven towards 0 and 1 from layer to layer (self-normalization),
    provided the weights use LeCun-normal initialization. In other words,
    ``SELU(x) = SCALE * ELU(x, alpha=ALPHA)``.

    Derivative: ``SCALE`` for x > 0, ``SCALE * ALPHA * e^x`` otherwise.
    Same numerical precautions as `ELU`. The constants are fixed (not
    arguments) because self-normalization holds only for these values.

    Range limit: for x > ``float64 max / SCALE`` (~1.71e308) the true value
    ``SCALE * x`` exceeds the largest float64, so the result is inf with an
    overflow RuntimeWarning. This is the only activation here whose output
    can exceed its input in magnitude.
    """

    ALPHA = 1.6732632423543772
    SCALE = 1.0507009873554805

    def _forward(self, input_array, training):
        self._cached_input = input_array
        negative_part = self.ALPHA * np.expm1(np.minimum(input_array, 0.0))
        return self.SCALE * np.where(input_array > 0, input_array, negative_part)

    def _backward(self, upstream_grad):
        negative_derivative = self.ALPHA * np.exp(np.minimum(self._cached_input, 0.0))
        local_derivative = self.SCALE * np.where(self._cached_input > 0, 1.0, negative_derivative)
        return upstream_grad * local_derivative


class Softplus(Activation):
    """Softplus ``f(x) = ln(1 + e^x)``, a smooth ReLU, range (0, inf).

    Derivative: ``f'(x) = e^x / (1 + e^x) = sigmoid(x)`` (via `stable_sigmoid`).

    Numerics: the naive formula returns inf for x > ~709. For x >= 0,
    ``ln(1 + e^x) = ln(e^x (e^-x + 1)) = x + ln(1 + e^-x)``; for x < 0 the
    definition already has ``e^x = e^-|x|``. Both cases together:
    ``max(x, 0) + log1p(exp(-|x|))``, where ``exp(-|x|)`` lies in (0, 1] and
    ``log1p`` stays accurate when its argument is tiny. (``np.logaddexp(0, x)``
    gives the same value but emits a RuntimeWarning for NaN input.)
    """

    def _forward(self, input_array, training):
        self._cached_input = input_array
        return np.maximum(input_array, 0.0) + np.log1p(np.exp(-np.abs(input_array)))

    def _backward(self, upstream_grad):
        return upstream_grad * stable_sigmoid(self._cached_input)


class Softmax(Activation):
    """Row-wise softmax for inputs of shape ``(n_samples, n_classes)``.

    ``s_i = e^{z_i} / sum_j e^{z_j}`` in every row; each row of the output is
    a probability distribution.

    Numerics: the row maximum is subtracted first. ``softmax(z - c) =
    softmax(z)`` for any constant c (shift invariance), and after the shift
    every exponent is <= 0, so nothing overflows; the largest term is
    ``e^0 = 1``, so the denominator is >= 1 and never 0.

    Infinite logits: ``-inf`` gives probability exactly 0 (useful for
    masking classes), as long as the row has a finite maximum. A row whose
    maximum is ``+inf`` or which contains only ``-inf`` has no well-defined
    softmax and gives NaN, silently, like a row containing NaN. Rows never
    affect each other.

    Backward: not element-wise. The Jacobian of one row is
    ``J_ij = ds_i/dz_j = s_i (delta_ij - s_j)``; contracting it with ``g``
    gives ``dL/dz_j = sum_i g_i J_ij = s_j (g_j - sum_i g_i s_i)``, so the
    (K, K) Jacobian is never built. Consequences: every gradient row sums to
    0, and a constant upstream gradient gives 0.

    Raises:
        ValueError: (from `forward`) if the input is not 2-D or has no
            columns.
    """

    def _forward(self, input_array, training):
        if input_array.ndim != 2 or input_array.shape[1] == 0:
            raise ValueError(
                "Softmax expects a 2-D array (n_samples, n_classes) with at least "
                f"one class, got shape {input_array.shape}"
            )
        # Shifted values are <= 0. "over": a finite difference such as
        # -1e308 - 1e308 may overflow to -inf, and exp(-inf) = 0 is then the
        # correct probability. "invalid": a row without a finite maximum
        # (+inf, or only -inf) gives inf - inf = NaN, which propagates
        # silently like NaN input.
        with np.errstate(over="ignore", invalid="ignore"):
            shifted_logits = input_array - np.max(input_array, axis=1, keepdims=True)
        exp_values = np.exp(shifted_logits)
        self._cached_output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        return self._cached_output

    def _backward(self, upstream_grad):
        weighted_sum = np.sum(upstream_grad * self._cached_output, axis=1, keepdims=True)
        return self._cached_output * (upstream_grad - weighted_sum)


class Swish(Activation):
    """Swish / SiLU: ``f(x) = x * sigmoid(x)``.

    Derivative (product rule, ``s = sigmoid(x)``, ``s' = s (1 - s)``):
    ``f'(x) = s + x s (1 - s) = s (1 + x (1 - s))``; ``f'(0) = 1/2``.

    Properties: smooth, unbounded above, bounded below, *not* monotonic
    (minimum ~ -0.2785 at x ~ -1.2785). Because ``sigmoid(-x) = 1 - sigmoid(x)``,
    ``f(x) - f(-x) = x``.

    Numerics: `stable_sigmoid` never overflows. For x below ~-745 ``s``
    underflows to 0 and ``f(x) = 0``, the correctly rounded value of
    ``x e^x`` there.
    """

    def _forward(self, input_array, training):
        self._cached_input = input_array
        self._cached_sigmoid = stable_sigmoid(input_array)
        return input_array * self._cached_sigmoid

    def _backward(self, upstream_grad):
        x, s = self._cached_input, self._cached_sigmoid
        return upstream_grad * s * (1.0 + x * (1.0 - s))


SiLU = Swish  # the same function under its other common name


class GELU(Activation):
    """Gaussian error linear unit, tanh approximation.

    Exact definition: ``f(x) = x * Phi(x)`` with ``Phi`` the standard normal
    CDF. NumPy has no ``erf``, so the standard approximation is used:

        f(x) = 0.5 x (1 + tanh(u)),   u = sqrt(2/pi) (x + 0.044715 x^3)

    Its largest deviation from the exact GELU is ~4.7e-4.

    Numerics:

    * ``1 + tanh(u) = 2 sigmoid(2u)``, hence ``f(x) = x * sigmoid(2u)``. For
      x < ~-8, ``1 + tanh(u)`` cancels to exactly 0, while the sigmoid form
      keeps full relative precision (e.g. f(-10) ~ -1.2e-37 instead of 0).
    * ``x^3`` overflows for |x| > ~5.6e102. ``u`` and ``u'`` are computed from
      ``clip(x, -50, 50)``: for |x| >= 50 ``sigmoid(2u)`` is already exactly
      0 or 1 in float64, so ``s (1 - s) = 0`` and the clipping changes neither
      the value ``x * s`` nor the derivative.

    Derivative, with ``s = sigmoid(2u)`` and
    ``u' = sqrt(2/pi) (1 + 3 * 0.044715 x^2)``:
    ``f'(x) = s + x * s (1 - s) * 2u'``; ``f'(0) = 1/2``.

    Properties: smooth, *not* monotonic (minimum ~ -0.1700 at x ~ -0.7525);
    ``u`` is odd, so ``f(x) - f(-x) = x`` as for `Swish`.
    """

    _SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)
    _CUBIC_COEFFICIENT = 0.044715
    _CLIP_BOUND = 50.0  # beyond this sigmoid(2u) is exactly 0 or 1

    def _clipped(self, input_array):
        return np.clip(input_array, -self._CLIP_BOUND, self._CLIP_BOUND)

    def _forward(self, input_array, training):
        clipped = self._clipped(input_array)
        inner = self._SQRT_2_OVER_PI * (clipped + self._CUBIC_COEFFICIENT * clipped ** 3)
        self._cached_input = input_array
        self._cached_sigmoid = stable_sigmoid(2.0 * inner)
        return input_array * self._cached_sigmoid

    def _backward(self, upstream_grad):
        x, s = self._cached_input, self._cached_sigmoid
        clipped = self._clipped(x)
        inner_derivative = self._SQRT_2_OVER_PI * (
            1.0 + 3.0 * self._CUBIC_COEFFICIENT * clipped ** 2
        )
        local_derivative = s + x * s * (1.0 - s) * 2.0 * inner_derivative
        return upstream_grad * local_derivative
