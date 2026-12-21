"""Free-form networks: `Module`, the operations `add` and `concat`, and `no_grad`.

A `Network` is a fixed sequence of layers. A `Module` is written as ordinary
Python code: create the layers in ``__init__``, use them in ``forward``:

    class Residual(Module):
        def __init__(self, rng):
            self.hidden = Dense(8, 8, random_generator=rng)
            self.relu = ReLU()
            self.output = Dense(8, 3, random_generator=rng)
            self.softmax = Softmax()

        def forward(self, x):
            h = self.relu(self.hidden(x))
            return self.softmax(self.output(h + x))        # a skip connection

    network = Residual(rng)
    probabilities = network(X, training=True)
    network.backward(loss.gradient(y, probabilities))      # fills every parameter.grad

There is no ``backward`` to write. While ``forward`` runs, every layer call
and every `add` / `concat` is recorded on a tape; ``backward`` replays the
tape in reverse with the existing ``backward`` of every layer. A `Module`
follows the layer protocol, so `fit`, `predict`, the optimizers and
`Network` work with it unchanged, and modules can contain modules.

Inside ``forward``, x is a `Value`, not an array. NumPy functions refuse a
`Value`: their result would be missing on the tape and its gradient silently
lost.

Math: docs/chapters/module.tex.
"""

import contextlib
import contextvars
import copy
import functools

import numpy as np

from mlkit._validation import as_float_array

# A ContextVar instead of a global: no_grad in one thread does not affect another.
_grad_enabled = contextvars.ContextVar("mlkit_grad_enabled", default=True)


@contextlib.contextmanager
def no_grad():
    """Context in which ``forward`` keeps nothing for ``backward``.

        with no_grad():
            outputs = network.forward(X)

    Every layer normally keeps arrays from its last forward pass, because
    ``backward`` needs them. Inside `no_grad` they are freed as soon as the
    next layer has its input, so a forward pass needs the memory of about
    one layer instead of all of them. ``backward`` after such a forward
    raises RuntimeError. `predict` and `evaluate` use it themselves.

    Independent of ``training``: that flag selects *what* is computed (e.g.
    dropout), `no_grad` whether gradients can follow. Gradients with
    ``training=False`` are therefore possible (e.g. for saliency maps).
    """
    token = _grad_enabled.set(False)
    try:
        yield
    finally:
        _grad_enabled.reset(token)


def grad_enabled():
    """bool: False inside `no_grad`, True otherwise."""
    return _grad_enabled.get()


def check_training(training):
    """Raise TypeError unless `training` is a bool."""
    if not isinstance(training, (bool, np.bool_)):
        raise TypeError(f"training must be a bool, got {type(training).__name__}")


class Value:
    """An array inside ``Module.forward``, connected to the tape.

    Created by the module, not by hand. It can be passed to layers and
    modules (``layer(x)``), to `add` and `concat`, and added with ``+``.

    Attributes:
        data (np.ndarray): The array. For reading only (e.g. to print it):
            anything computed from it is unknown to the tape.
        shape (tuple[int, ...]): Shape of the array.
    """

    __slots__ = ("data", "_tape", "_index")
    __array_ufunc__ = None      # np.exp(value) and array + value raise TypeError

    def __init__(self, data, tape, index):
        self.data = data
        self._tape = tape
        self._index = index

    @property
    def shape(self):
        return self.data.shape

    def __add__(self, other):
        return add(self, other)

    def __radd__(self, other):
        return add(other, self)         # other is not a Value: a clear TypeError

    def __array__(self, *args, **kwargs):
        raise TypeError("a Value is not an array: inside Module.forward call layers as layer(x) "
                        "and combine values with add (or +) and concat")

    def __repr__(self):
        return f"Value(shape={self.shape})"


class _Tape:
    """The calls of one forward pass, in order.

    Every `Value` has an index; index 0 is the module input. An entry
    ``(backward, parameters, inputs, output)`` says that `output` was
    computed from `inputs` (indices), and ``backward(gradient)`` returns the
    gradient for each of them. The order of recording is a valid order of
    computation, so its reverse is a valid order for backpropagation.
    """

    def __init__(self, training):
        self.training = training
        self.recording = grad_enabled()
        self.entries = []
        self.n_values = 0

    def new_value(self, data):
        value = Value(data, self, self.n_values)
        self.n_values += 1
        return value

    def record(self, data, inputs, backward, parameters=()):
        output = self.new_value(data)
        if self.recording:
            self.entries.append((backward, parameters, [value._index for value in inputs], output._index))
        return output

    def call_layer(self, layer, value):
        """Run one layer and record it."""
        data = layer.forward(value.data, training=self.training)
        if not self.recording:
            return self.new_value(data)
        # A shallow copy keeps the caches of *this* call (layers replace their
        # caches, never modify them) and shares the Parameter objects. So one
        # layer can be used several times in a forward pass.
        call = copy.copy(layer)
        return self.record(data, [value], lambda gradient: (call.backward(gradient),), tuple(layer.parameters))

    def backward(self, output_index, upstream_grad):
        """Replay in reverse; return the input gradient and ``{parameter: gradient}``."""
        gradients = {output_index: upstream_grad}
        parameter_gradients = {}
        for backward, parameters, inputs, output in reversed(self.entries):
            # Complete here: everything that used this value was recorded later.
            gradient = gradients.pop(output, None)
            if gradient is None:
                continue                            # the result was never used
            for index, contribution in zip(inputs, backward(gradient)):
                # A value used several times gets the sum of the gradients.
                # Never +=: a backward may return the array it was given.
                gradients[index] = gradients[index] + contribution if index in gradients else contribution
            for parameter in parameters:
                previous = parameter_gradients.get(parameter)
                parameter_gradients[parameter] = parameter.grad if previous is None else previous + parameter.grad
        # Every value comes from the module input (index 0), so it has a gradient.
        return gradients[0], parameter_gradients


def _common_tape(values, operation):
    """The tape of `values`, or raise if they are not Values of one tape."""
    for value in values:
        if not isinstance(value, Value):
            raise TypeError(f"{operation} expects Values (inside Module.forward), got {type(value).__name__}")
    if any(value._tape is not values[0]._tape for value in values):
        raise ValueError(f"{operation}: the values come from different forward passes")
    return values[0]._tape


def add(first, second):
    """Element-wise sum of two Values of the same shape; also ``first + second``.

    The gradient goes unchanged to both (the skip connection of a residual
    network). No broadcasting.

    Raises:
        TypeError: If an argument is not a `Value`.
        ValueError: If the shapes differ, or the values come from different
            forward passes.
    """
    tape = _common_tape((first, second), "add")
    if first.shape != second.shape:
        raise ValueError(f"add needs equal shapes, got {first.shape} and {second.shape}")
    return tape.record(first.data + second.data, [first, second], lambda gradient: (gradient, gradient))


def concat(values):
    """Join Values of shape ``(n_samples, d_i)`` into ``(n_samples, sum of d_i)``.

    The gradient is cut back into the same columns.

    Args:
        values (list or tuple of Value): At least one, all 2-D with the same
            number of rows.

    Raises:
        TypeError: If `values` is not a list or tuple of Values.
        ValueError: If it is empty, a value is not 2-D, the numbers of rows
            differ, or the values come from different forward passes.
    """
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"concat expects a list or tuple of Values, got {type(values).__name__}")
    if not values:
        raise ValueError("concat needs at least one value")
    tape = _common_tape(values, "concat")
    shapes = [value.shape for value in values]
    if any(len(shape) != 2 for shape in shapes) or len({shape[0] for shape in shapes}) != 1:
        raise ValueError(f"concat needs 2-D values with the same number of rows, got shapes {shapes}")
    boundaries = np.cumsum([shape[1] for shape in shapes])[:-1]
    return tape.record(np.concatenate([value.data for value in values], axis=1), list(values),
                       lambda gradient: np.split(gradient, boundaries, axis=1))


def _apply(layer, value):
    """Apply a layer, network or module to a `Value`."""
    if isinstance(layer, Layer):
        return layer._apply_to(value)
    return value._tape.call_layer(layer, value)     # follows the protocol without the base class


class Layer:
    """Base class of everything that can be called inside ``Module.forward``.

    It adds only ``layer(x)`` to the layer protocol (``forward``,
    ``backward``, ``parameters``). For an array, ``layer(X, training=...)``
    is ``layer.forward(X, training=...)``.

    A subclass must replace its caches in ``forward``, never modify them in
    place: a tape keeps the caches of earlier calls.
    """

    def __call__(self, x, training=None):
        if isinstance(x, Value):
            if training is not None:
                raise TypeError("inside Module.forward do not pass training: it is set by the call of the module")
            return self._apply_to(x)
        return self.forward(x, training=False if training is None else training)

    def _apply_to(self, value):
        return value._tape.call_layer(self, value)


def _find_layers(item):
    """Yield the layers in `item`: a layer, or a list, tuple or dict of them (nested)."""
    if isinstance(item, (list, tuple)):
        for element in item:
            yield from _find_layers(element)
    elif isinstance(item, dict):
        yield from _find_layers(list(item.values()))
    elif not isinstance(item, type) and all(hasattr(item, name) for name in ("forward", "backward", "parameters")):
        yield item


class Module(Layer):
    """Base class for networks with a free-form ``forward``.

    A subclass creates its layers as attributes and implements
    ``forward(self, x)``, which gets a `Value` and returns a `Value`. It may
    use layers, networks and other modules (``self.layer(x)``), `add`,
    `concat`, and any Python control flow. The same layer may be used
    several times: its gradients are then summed (shared weights).

    From outside, a module is a layer: ``module(X, training=True)``, or the
    same as ``module.forward(X, training=True)``, takes and returns arrays,
    and ``module.backward(G)`` fills the gradients. (``forward`` of every
    subclass is wrapped to do this: given an array it starts a tape, given a
    `Value`, i.e. inside another module, it only runs your code.)

    Attributes:
        parameters (tuple[Parameter, ...]): The parameters of all layers
            stored in attributes, also inside lists, tuples and dicts, in
            the order of creation, each once.
    """

    _tape = None            # tape of the last successful forward
    _output = None          # its (index, shape)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "forward" in cls.__dict__:
            user_forward = cls.__dict__["forward"]

            @functools.wraps(user_forward)
            def forward(self, x, training=False):
                if isinstance(x, Value):
                    return user_forward(self, x)
                return self._run(user_forward, x, training)

            cls.forward = forward

    def forward(self, x, training=False):
        """Implemented by subclasses as ``forward(self, x)``."""
        raise NotImplementedError(f"{type(self).__name__} must implement forward(self, x)")

    @property
    def parameters(self):
        layers = _find_layers(list(vars(self).values()))
        # dict.fromkeys: each parameter once, in order (a layer may be stored twice).
        return tuple(dict.fromkeys(parameter for layer in layers for parameter in layer.parameters))

    def _apply_to(self, value):
        return self.forward(value)          # recorded on the tape of the outer module

    def _run(self, user_forward, input_array, training):
        """One forward pass on an array: start a tape, run the code, keep the tape."""
        check_training(training)
        # Dropped first: its caches are freed before the new ones are made,
        # and after a failed forward backward() must not use the old ones.
        self._tape = self._output = None
        input_array = as_float_array(input_array, "X")
        tape = _Tape(bool(training))
        output = user_forward(self, tape.new_value(input_array))
        if not isinstance(output, Value):
            raise TypeError(f"{type(self).__name__}.forward must return a Value, got {type(output).__name__}")
        if output._tape is not tape:
            raise ValueError(f"{type(self).__name__}.forward returned a value of another forward pass")
        if tape.recording:
            known = set(self.parameters)
            for _, parameters, _, _ in tape.entries:
                for parameter in parameters:
                    if parameter not in known:
                        raise ValueError(
                            f"{type(self).__name__}.forward uses a layer that is not stored in an attribute "
                            f"(its parameter '{parameter.name}' would never be trained); create layers in __init__"
                        )
            self._tape, self._output = tape, (output._index, output.shape)
        # Never the caller's own array, even if forward returns x itself.
        return output.data.copy() if output.data is input_array else output.data

    def backward(self, upstream_grad):
        """Backpropagate through the last forward pass.

        Stores the gradient of every parameter in its ``grad``. A parameter
        that did not influence the output gets a gradient of zeros.

        Args:
            upstream_grad (array_like): ``dL/d(output)``, with exactly the
                shape of the last output.

        Returns:
            np.ndarray: ``dL/d(input)``.

        Raises:
            RuntimeError: If there was no successful forward pass, or it ran
                inside `no_grad`.
            TypeError: If `upstream_grad` does not contain real numbers.
            ValueError: If it has a different shape.
        """
        if self._tape is None:
            raise RuntimeError("backward() called before a successful forward() (outside no_grad)")
        upstream_grad = as_float_array(upstream_grad, "upstream_grad")
        index, shape = self._output
        if upstream_grad.shape != shape:
            raise ValueError(f"upstream_grad shape {upstream_grad.shape} does not match the output shape {shape}")
        input_gradient, gradients = self._tape.backward(index, upstream_grad)
        for parameter in self.parameters:
            gradient = gradients.get(parameter)
            parameter._take_grad(np.zeros(parameter.shape) if gradient is None else gradient)
        return input_gradient

    def __repr__(self):
        lines = [f"    {name}={value!r}," for name, value in vars(self).items()
                 if any(True for _ in _find_layers(value))]
        return f"{type(self).__name__}(\n" + "\n".join(lines) + "\n)" if lines else f"{type(self).__name__}()"
