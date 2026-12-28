"""Weight penalties (L1, L2) against overfitting.

A penalty makes large weights expensive. Training then minimizes

    objective = data loss + sum over regularized parameters of penalty(W)

A layer attaches a regularizer to its weights, and `fit` does the rest:

    Dense(784, 256, random_generator=rng, weight_regularizer=L2(1e-4))

In a hand-written loop the gradient of the penalty must be added between
``backward`` and ``step``; without it the regularizers have no effect:

    network.backward(loss.gradient(y, outputs))
    add_penalty_gradients(network.parameters)
    optimizer.step()

The penalty belongs to the `Parameter`, not to the backward pass of the
layer: weights used in two places of a `Module` are penalized once, not once
per use, and the gradients of the layers stay those of the data loss.

A regularizer is any object with ``value(weights)`` returning a float and
``gradient(weights)`` returning an array of the shape of the weights.

Math: docs/chapters/regularizers.tex.
"""

import numpy as np

from mlkit._validation import as_float_array, finite_float


class _Penalty:
    """Shared constructor: a finite, non-negative `strength`."""

    def __init__(self, strength):
        self._strength = finite_float(strength, "strength")
        if self._strength < 0:
            raise ValueError(f"strength must be non-negative, got {self._strength}")

    @property
    def strength(self):
        """float: The factor lambda >= 0 (read-only)."""
        return self._strength

    def __repr__(self):
        return f"{type(self).__name__}(strength={self.strength})"


class L2(_Penalty):
    """``strength / 2 * sum(W ** 2)``, with the gradient ``strength * W``.

    Pulls every weight toward 0 in proportion to its size, so mainly the
    large ones shrink. Because of the factor 1/2, plain SGD with this penalty
    multiplies the weights by ``1 - learning_rate * strength`` per step
    (weight decay). Libraries without the factor 1/2 need half the strength
    for the same effect.

    Args:
        strength (float): lambda >= 0, e.g. 1e-4. With 0 there is no penalty.

    Raises:
        TypeError: If `strength` is not a real number.
        ValueError: If `strength` is negative or not finite.
    """

    def value(self, weights):
        """float: The penalty of an array of any shape."""
        weights = as_float_array(weights, "weights")
        return float(0.5 * self.strength * np.vdot(weights, weights))

    def gradient(self, weights):
        """np.ndarray: New array ``strength * W``."""
        return self.strength * as_float_array(weights, "weights")


class L1(_Penalty):
    """``strength * sum(|W|)``, with the gradient ``strength * sign(W)``.

    Pulls every weight toward 0 with the same force whatever its size, so
    weights that the data do not need end up near 0. They are rarely exactly
    0: a gradient step jumps back and forth over 0. At ``W = 0``, where the
    derivative does not exist, 0 is used.

    Args:
        strength (float): lambda >= 0, e.g. 1e-5. With 0 there is no penalty.

    Raises:
        TypeError: If `strength` is not a real number.
        ValueError: If `strength` is negative or not finite.
    """

    def value(self, weights):
        """float: The penalty of an array of any shape."""
        return float(self.strength * np.sum(np.abs(as_float_array(weights, "weights"))))

    def gradient(self, weights):
        """np.ndarray: New array ``strength * sign(W)``."""
        return self.strength * np.sign(as_float_array(weights, "weights"))


def penalty(parameters):
    """Sum of the penalties of all regularized parameters.

    Args:
        parameters (Iterable[Parameter]): E.g. ``network.parameters``.

    Returns:
        float: 0.0 if no parameter has a regularizer.
    """
    return float(sum(parameter.regularizer.value(parameter.value)
                     for parameter in parameters if parameter.regularizer is not None))


def add_penalty_gradients(parameters):
    """Add the gradient of its penalty to the ``grad`` of every regularized parameter.

    Call it once after every ``backward`` and before the optimizer's step
    (`fit` does). A second call would add the penalty a second time.

    Args:
        parameters (Iterable[Parameter]): E.g. ``network.parameters``.

    Raises:
        RuntimeError: If a regularized parameter has no gradient yet; no
            gradient is changed then.
    """
    regularized = [parameter for parameter in parameters if parameter.regularizer is not None]
    for parameter in regularized:
        if parameter.grad is None:
            raise RuntimeError(f"parameter {parameter.name!r} has no gradient; call backward() first")
    for parameter in regularized:
        parameter._take_grad(parameter.grad + parameter.regularizer.gradient(parameter.value))
