"""Optimizers: update parameters from their gradients.

After ``network.backward(...)`` every parameter holds its gradient in
``parameter.grad``. An optimizer turns these gradients into new values:

    optimizer = SGD(network.parameters, learning_rate=0.1)
    for X_batch, y_batch in batches:
        network.backward(loss.gradient(y_batch, network.forward(X_batch, training=True)))
        optimizer.step()

Every gradient is used exactly once: `Optimizer.step` sets ``grad`` back to
None after the update, so a second ``step()`` without a new ``backward()``
raises RuntimeError instead of silently applying the same gradient twice.

Adding an optimizer: subclass `Optimizer` and implement `_update`. The
public `step` does the checks, so subclasses contain only the update rule.

Math: docs/chapters/optimizers.tex.
"""

from mlkit._validation import finite_float
from mlkit.parameter import Parameter


class Optimizer:
    """Base class (contract) for optimizers.

    Template method: `step` checks that every parameter has a gradient,
    calls `_update` once per parameter and then clears the gradients.

    Subclasses implement ``_update(parameter)``: it receives a parameter
    whose ``grad`` is set, and must assign a new array
    (``parameter.value = ...``), never modify one in place (the stored arrays
    are read-only anyway).

    Args:
        parameters (iterable of Parameter): The parameters to update, e.g.
            ``network.parameters``. Read once and stored as a tuple, so a
            generator works too.

    Attributes:
        parameters (tuple[Parameter, ...]): The parameters, in the given order.

    Raises:
        TypeError: If `parameters` is a single Parameter (pass a tuple such
            as ``(layer.weights,)``), is not iterable, or contains anything
            that is not a Parameter.
        ValueError: If `parameters` is empty or contains the same Parameter
            object twice (it would be updated twice per step). Two distinct
            parameters with equal values are fine.
    """

    def __init__(self, parameters):
        # Checked before iterating: a Parameter is not iterable, and the
        # generic message below would not say what went wrong.
        if isinstance(parameters, Parameter):
            raise TypeError(
                "parameters must be an iterable of Parameter, got a single Parameter; "
                "pass a tuple such as (layer.weights,)"
            )

        try:
            parameters = tuple(parameters)
        except TypeError:
            raise TypeError(
                f"parameters must be an iterable of Parameter, got {type(parameters).__name__}"
            ) from None

        if not parameters:
            raise ValueError("an optimizer needs at least one parameter")

        for index, parameter in enumerate(parameters):
            if not isinstance(parameter, Parameter):
                raise TypeError(
                    f"parameter {index} is {type(parameter).__name__}, expected Parameter"
                )

        # Parameter hashes by identity, so this finds the same object twice,
        # not equal values.
        if len(set(parameters)) != len(parameters):
            raise ValueError("parameters must not contain the same Parameter twice")

        self.parameters = parameters

    def step(self):
        """Update every parameter once from its gradient, then clear the gradients.

        All gradients are checked before any parameter changes, so a missing
        gradient leaves every parameter unchanged. Each gradient is cleared
        (set to None) right after its parameter is updated: every gradient
        is used exactly once, even if an update raises part of the way
        through (then the parameters updated so far have ``grad`` None).

        Raises:
            RuntimeError: If a parameter has no gradient, i.e. ``step`` was
                called before ``backward``, or twice after one ``backward``.
        """
        for parameter in self.parameters:
            if parameter.grad is None:
                raise RuntimeError(
                    f"parameter '{parameter.name}' has no gradient; "
                    "call backward() before every step()"
                )

        # Cleared right after each update, so even if a later _update raises,
        # no gradient that has been applied can be applied a second time.
        for parameter in self.parameters:
            self._update(parameter)
            parameter.grad = None

    def _update(self, parameter):
        """Update one parameter from ``parameter.grad`` (implemented by subclasses).

        Args:
            parameter (Parameter): A parameter whose ``grad`` is not None.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement _update")


class SGD(Optimizer):
    """Stochastic gradient descent: ``theta <- theta - learning_rate * grad``.

    "Stochastic" because the gradient usually comes from a random mini-batch
    and is therefore a random, unbiased estimate of the full gradient.

    Args:
        parameters (iterable of Parameter): See `Optimizer`. Checked first.
        learning_rate (float, optional): Step size eta > 0. Default 0.01.
            Checked after `parameters`, so with both invalid the error is
            about `parameters`.

    Attributes:
        learning_rate (float): Validated on every assignment, so it can be
            changed between steps (e.g. by a learning-rate schedule) but
            never set to an invalid value.

    Raises:
        TypeError: For invalid `parameters` (see `Optimizer`), or if
            `learning_rate` is not a real number (bools and strings
            included).
        ValueError: For invalid `parameters`, or if `learning_rate` is not
            finite or not positive.
    """

    def __init__(self, parameters, learning_rate=0.01):
        super().__init__(parameters)
        self.learning_rate = learning_rate   # through the validating setter

    @property
    def learning_rate(self):
        """float: Step size eta > 0."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        value = finite_float(value, "learning_rate")
        if value <= 0:
            raise ValueError(f"learning_rate must be positive, got {value}")
        self._learning_rate = value

    def _update(self, parameter):
        """Apply ``theta <- theta - learning_rate * grad`` (assignment, not in place)."""
        parameter.value = parameter.value - self.learning_rate * parameter.grad

    def __repr__(self):
        return f"SGD(learning_rate={self.learning_rate}, n_parameters={len(self.parameters)})"
