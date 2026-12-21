"""Layers with trainable parameters.

`Dense` is the fully connected (affine) layer of a multilayer perceptron:

    Z = X W + b

for a batch ``X`` of shape ``(n_samples, input_dim)``, weights ``W`` of shape
``(input_dim, output_dim)`` and a bias ``b`` of shape ``(output_dim,)``
(added to every row). It has no built-in activation: activations are
separate layers, e.g. ``[Dense(4, 8, ...), ReLU(), Dense(8, 3, ...), Softmax()]``.

Layer protocol (shared with the activations)
--------------------------------------------
* ``forward(X, training=False)`` returns the output and caches what
  ``backward`` needs (nothing inside `mlkit.neural_network.module.no_grad`).
* ``backward(G)`` receives ``G = dL/dZ`` with exactly the shape of the last
  output, stores the parameter gradients in ``parameter.grad`` and returns
  ``dL/dX``. Calling it before ``forward`` raises RuntimeError.
* Parameter gradients are batch *sums*; the 1/n of the mean loss is already
  in ``G`` (the loss owns the averaging), so layers never divide by the
  batch size.
* No method modifies its arguments in place; ``forward`` caches its input by
  reference, so callers must not modify it before the matching ``backward``.

Math and derivations: docs/chapters/layers.tex.
"""

import numpy as np

from mlkit._validation import as_float_array, positive_int
from mlkit.neural_network.initializers import GlorotUniform, Zeros
from mlkit.neural_network.module import Layer, grad_enabled
from mlkit.parameter import Parameter


def _initial_value(initializer, shape, random_generator, what):
    """Call an initializer and check that it returned real numbers of `shape`."""
    if not callable(initializer):
        raise TypeError(f"{what} must be callable as initializer(shape, random_generator), "
                        f"got {type(initializer).__name__}")
    value = as_float_array(initializer(shape, random_generator), what)
    if value.shape != shape:
        raise ValueError(f"{what} returned shape {value.shape}, expected {shape}")
    return value


class Dense(Layer):
    """Fully connected layer ``Z = X W + b``.

    Gradients (derivation in docs/chapters/layers.tex), with ``G = dL/dZ``:

        dL/dW = X^T G         shape (input_dim, output_dim)
        dL/db = sum_rows(G)   shape (output_dim,)
        dL/dX = G W^T         shape (n_samples, input_dim)

    Args:
        input_dim (int): Number of input features (positive).
        output_dim (int): Number of output units (positive).
        random_generator (np.random.Generator): Keyword-only, required.
            Source of the initial values; the weights are drawn first, then
            the bias.
        weight_initializer (callable, optional): ``f(shape, generator)``
            returning the initial weights for ``shape = (input_dim,
            output_dim)``; any object from `initializers` works. Default
            `GlorotUniform`.
        bias_initializer (callable, optional): Same protocol; it is called
            with ``shape = (1, output_dim)`` (initializers produce 2-D
            arrays) and the result is flattened to ``(output_dim,)``.
            Default `Zeros`.

    Attributes:
        input_dim (int), output_dim (int): The layer sizes.
        weights (Parameter): ``W``, named ``"weights"``.
        bias (Parameter): ``b``, named ``"bias"``.

    Raises:
        TypeError: If a size is not an integer, `random_generator` is not an
            ``np.random.Generator``, an initializer is not callable or
            returns non-real data.
        ValueError: If a size is not positive or an initializer returns the
            wrong shape.
    """

    def __init__(self, input_dim, output_dim, *, random_generator,
                 weight_initializer=None, bias_initializer=None):
        self.input_dim = positive_int(input_dim, "input_dim")
        self.output_dim = positive_int(output_dim, "output_dim")
        if not isinstance(random_generator, np.random.Generator):
            raise TypeError(
                "random_generator must be a np.random.Generator (e.g. np.random.default_rng(0)), "
                f"got {type(random_generator).__name__}"
            )
        weight_initializer = GlorotUniform() if weight_initializer is None else weight_initializer
        bias_initializer = Zeros() if bias_initializer is None else bias_initializer

        weights = _initial_value(weight_initializer, (self.input_dim, self.output_dim),
                                 random_generator, "weight_initializer")
        bias = _initial_value(bias_initializer, (1, self.output_dim), random_generator, "bias_initializer")
        self.weights = Parameter(weights, "weights")
        self.bias = Parameter(bias.reshape(self.output_dim), "bias")
        self._input = None            # X of the last successful forward
        self._forward_weights = None  # W used in that forward

    @property
    def parameters(self):
        """tuple[Parameter, Parameter]: ``(weights, bias)``, the same objects on every access."""
        return (self.weights, self.bias)

    def forward(self, input_array, training=False):
        """Compute ``Z = X W + b`` and cache ``X`` and ``W`` for `backward`.

        Args:
            input_array (array_like): ``X``, shape ``(n_samples, input_dim)``.
                An empty batch (0 rows) is allowed.
            training (bool, optional): Part of the layer protocol; ignored.

        Returns:
            np.ndarray: New float64 array ``Z`` of shape ``(n_samples, output_dim)``.

        Raises:
            TypeError: If `input_array` does not contain real numbers.
            ValueError: If `input_array` is not 2-D with ``input_dim`` columns.
        """
        input_array = as_float_array(input_array, "X")
        if input_array.ndim != 2 or input_array.shape[1] != self.input_dim:
            raise ValueError(
                f"Dense expects input of shape (n_samples, {self.input_dim}), got {input_array.shape}"
            )
        weights = self.weights.value  # read-only; a later update assigns a new array
        output = input_array @ weights
        output += self.bias.value     # in place: the product is a new array
        if grad_enabled():
            self._input, self._forward_weights = input_array, weights
        else:
            self._input = self._forward_weights = None
        return output

    def backward(self, upstream_grad):
        """Store ``dL/dW`` and ``dL/db`` in the parameters and return ``dL/dX``.

        The parameter gradients are overwritten, not accumulated, and they
        are batch sums (no division by the batch size). ``dL/dX`` uses the
        weights of the last forward pass, even if ``weights.value`` has been
        reassigned since.

        Args:
            upstream_grad (array_like): ``G = dL/dZ``, shape
                ``(n_samples, output_dim)`` of the last forward pass.

        Returns:
            np.ndarray: New float64 array ``dL/dX`` of shape ``(n_samples, input_dim)``.

        Raises:
            RuntimeError: If called before `forward`, or after a forward
                inside `no_grad`.
            TypeError: If `upstream_grad` does not contain real numbers.
            ValueError: If `upstream_grad` has any other shape.
        """
        if self._input is None:
            raise RuntimeError("backward() called before forward() (outside no_grad)")
        upstream_grad = as_float_array(upstream_grad, "upstream_grad")
        expected_shape = (self._input.shape[0], self.output_dim)
        if upstream_grad.shape != expected_shape:
            raise ValueError(
                f"upstream_grad shape {upstream_grad.shape} does not match the output shape {expected_shape}"
            )
        # New arrays that nobody else holds: handed over without a copy.
        self.weights._take_grad(self._input.T @ upstream_grad)
        self.bias._take_grad(upstream_grad.sum(axis=0))
        return upstream_grad @ self._forward_weights.T

    def __repr__(self):
        return f"Dense(input_dim={self.input_dim}, output_dim={self.output_dim})"
