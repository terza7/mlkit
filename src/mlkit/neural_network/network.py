"""A feed-forward network: an ordered sequence of layers.

    network = Network([
        Dense(4, 8, random_generator=rng), ReLU(),
        Dense(8, 3, random_generator=rng), Softmax(),
    ])
    probabilities = network.forward(X, training=True)
    network.backward(loss.gradient(y, probabilities))   # fills every parameter.grad
    for parameter in network.parameters: ...             # what an optimizer updates

`forward` applies the layers in order; `backward` applies their ``backward``
in reverse order, which is backpropagation (the chain rule, one layer at a
time). The training mode is passed explicitly to every ``forward`` call
(``training=True`` while training), not stored as a mode of the network.

Every layer follows the layer protocol: ``forward(X, training)``,
``backward(G)`` and a ``parameters`` attribute (an empty tuple for
activations). A `Network` follows it too, so networks can be nested. For
anything that is not a plain sequence (skip connections, several branches)
see `mlkit.neural_network.module.Module`.

Math: docs/chapters/network.tex.
"""

from collections.abc import Sequence

from mlkit.neural_network.module import Layer, _apply, check_training, grad_enabled


def _check_layer(layer, index):
    if isinstance(layer, type):
        raise TypeError(f"layer {index} is the class {layer.__name__}, not an instance; "
                        f"write {layer.__name__}(...)")
    for method in ("forward", "backward"):
        if not callable(getattr(layer, method, None)):
            raise TypeError(f"layer {index} ({type(layer).__name__}) has no {method}() method")
    if not hasattr(layer, "parameters"):
        raise TypeError(f"layer {index} ({type(layer).__name__}) has no 'parameters' attribute")


class Network(Layer):
    """Ordered sequence of layers with forward and backward passes.

    Args:
        layers (Sequence): A non-empty list or tuple of layers (objects with
            ``forward``, ``backward`` and ``parameters``). Copied into a
            tuple, so later changes to the list do not affect the network.

    Attributes:
        layers (tuple): The layers in forward order.

    Raises:
        TypeError: If `layers` is not a list or tuple (a single layer, a set,
            a generator, ...) or an element does not follow the layer
            protocol (including a layer class instead of an instance).
        ValueError: If `layers` is empty, contains the same layer object
            twice, or two layers share a `Parameter`. A layer used twice
            would overwrite its own cache in the second forward call, and a
            shared parameter would get its gradient overwritten instead of
            summed, so both would silently give wrong gradients.
    """

    def __init__(self, layers):
        if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
            raise TypeError(f"layers must be a list or tuple of layers, got {type(layers).__name__}")
        layers = tuple(layers)
        if not layers:
            raise ValueError("a network needs at least one layer")
        for index, layer in enumerate(layers):
            _check_layer(layer, index)
        if len({id(layer) for layer in layers}) != len(layers):
            raise ValueError("the same layer object appears more than once; create a new layer instead")
        parameters = [parameter for layer in layers for parameter in layer.parameters]
        if len({id(parameter) for parameter in parameters}) != len(parameters):
            raise ValueError("two layers share a Parameter; shared parameters are not supported")
        self.layers = layers
        self._forward_done = False

    @property
    def parameters(self):
        """tuple[Parameter, ...]: All trainable parameters, in layer order."""
        return tuple(parameter for layer in self.layers for parameter in layer.parameters)

    def forward(self, input_array, training=False):
        """Apply every layer in order.

        Args:
            input_array (array_like): Network input, e.g. ``(n_samples, n_features)``.
            training (bool, optional): Passed unchanged to every layer. True
                while training (layers such as dropout behave differently).
                Default False.

        Returns:
            np.ndarray: Output of the last layer.

        Raises:
            TypeError: If `training` is not a bool, or (from a layer) the
                input does not contain real numbers.
            ValueError: (from a layer) if a shape does not fit.
        """
        check_training(training)
        # A failed forward leaves some layers with new caches and some with
        # old ones; backward must not combine them.
        self._forward_done = False
        output = input_array
        for layer in self.layers:
            output = layer.forward(output, training=training)
        self._forward_done = grad_enabled()     # inside no_grad there are no caches
        return output

    def _apply_to(self, value):
        # Inside a Module every layer is recorded separately, so the same
        # network can be used several times in one forward pass.
        for layer in self.layers:
            value = _apply(layer, value)
        return value

    def backward(self, upstream_grad):
        """Backpropagate: apply every layer's ``backward`` in reverse order.

        Stores the gradient of every parameter in its ``grad`` and returns
        the gradient with respect to the network input.

        Args:
            upstream_grad (array_like): ``dL/d(output)``, the loss gradient,
                with exactly the shape of the last output.

        Returns:
            np.ndarray: ``dL/d(input)``.

        Raises:
            RuntimeError: If no forward pass has completed since the network
                was built, or the last one failed or ran inside `no_grad`.
            ValueError, TypeError: (from a layer) for a wrongly shaped or
                non-real gradient.
        """
        if not self._forward_done:
            raise RuntimeError("backward() called before a successful forward() (outside no_grad)")
        gradient = upstream_grad
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient

    def __repr__(self):
        inner = ",\n".join(f"    {layer!r}" for layer in self.layers)
        return f"Network([\n{inner},\n])"
