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

Optimizers: `SGD` (optionally with momentum or Nesterov momentum),
`AdaGrad`, `RMSProp`, `Adam` and `AdamW`. A `ParameterGroup` gives some of
the parameters their own settings.

Adding an optimizer: subclass `Optimizer` and implement `_update`. The
public `step` does the checks, so subclasses contain only the update rule.
The learning rate must be read with ``self._learning_rate_for(parameter)``,
otherwise the factors of the groups have no effect.

Math: docs/chapters/optimizers.tex.
"""
import numpy as np

from mlkit._validation import finite_float
from mlkit.parameter import Parameter


def _positive_float(value, name):
    """Return `value` as a Python float, or raise if it is not finite and > 0.

    Raises:
        TypeError: If `value` is not a real number (see `finite_float`).
        ValueError: If `value` is not finite or not positive.
    """
    value = finite_float(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _non_negative_float(value, name):
    """Return `value` as a Python float, or raise if it is not finite and >= 0.

    Raises:
        TypeError: If `value` is not a real number (see `finite_float`).
        ValueError: If `value` is not finite or negative.
    """
    value = finite_float(value, name)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _decay_rate(value, name):
    """Return `value` as a Python float, or raise if it is not in [0, 1).

    Used for momentum and for the decay rates of moving averages (rho, beta1,
    beta2): with 1 the average never forgets anything, a value below 0 has
    no meaning.

    Raises:
        TypeError: If `value` is not a real number (see `finite_float`).
        ValueError: If `value` is not finite or not in [0, 1).
    """
    value = finite_float(value, name)
    if not 0 <= value < 1:
        raise ValueError(f"{name} must be in [0, 1), got {value}")
    return value


# The update rules below work in place on arrays they have just created, never
# on stored ones: a new array for every operation would make a step of Adam
# about twice as slow. Results are the same, bit for bit, as from the formulas
# in the docstrings. `out=` with an explicit array (instead of ``a * b``) because
# NumPy returns immutable scalars, not arrays, for 0-d parameters.
def _product(first, second):
    """``first * second`` as a new, writable array of the shape of `second`."""
    return np.multiply(first, second, out=np.empty_like(second))


def _descend(parameter, step):
    """Assign ``parameter.value - step``. `step` must be a new array; it is reused."""
    parameter._take_value(np.subtract(parameter.value, step, out=step))


def _adaptive_step(learning_rate, grad, s, epsilon):
    """``learning_rate * grad / (sqrt(s) + epsilon)`` as a new array (AdaGrad, RMSProp)."""
    root = np.sqrt(s, out=np.empty_like(s))
    root += epsilon
    step = _product(learning_rate, grad)
    step /= root
    return step


class ParameterGroup:
    """Parameters that an optimizer updates with their own settings.

        weights = [p for p in network.parameters if p.name == "weights"]
        biases = [p for p in network.parameters if p.name == "bias"]
        optimizer = AdamW([ParameterGroup(weights),
                           ParameterGroup(biases, weight_decay=0.0)],
                          learning_rate=0.001, weight_decay=0.01)

    A setting that is not given is taken from the optimizer. The learning
    rate is a factor, not a value of its own:

        learning rate of the group = optimizer.learning_rate * learning_rate_factor

    so assigning ``optimizer.learning_rate`` (a learning-rate schedule) acts
    on all groups and keeps their proportions.

    The parameters themselves are checked by the optimizer, together with
    those of the other groups. A group may be empty (e.g. no biases).

    Args:
        parameters (iterable of Parameter): Read once and stored as a tuple.
        learning_rate_factor (float, optional): Keyword-only, > 0. Default 1.
        weight_decay (float or None, optional): Keyword-only, >= 0. Replaces
            the optimizer's weight decay; only for `AdamW`, every other
            optimizer raises ValueError. Default None: the optimizer's value.

    Attributes:
        parameters (tuple[Parameter, ...]), learning_rate_factor (float),
        weight_decay (float or None): As given, read-only.

    Raises:
        TypeError: If `parameters` is not iterable or a setting is not a
            real number.
        ValueError: If a setting is not finite, `learning_rate_factor` is not
            positive or `weight_decay` is negative.
    """

    def __init__(self, parameters, *, learning_rate_factor=1.0, weight_decay=None):
        try:
            self._parameters = tuple(parameters)
        except TypeError:
            raise TypeError(
                f"parameters must be an iterable of Parameter, got {type(parameters).__name__}"
            ) from None

        self._learning_rate_factor = _positive_float(learning_rate_factor, "learning_rate_factor")
        # None: use the optimizer's value. 0.0 is a value of its own.
        self._weight_decay = None if weight_decay is None else _non_negative_float(weight_decay, "weight_decay")

    @property
    def parameters(self):
        """tuple[Parameter, ...]: The parameters of the group (read-only)."""
        return self._parameters

    @property
    def learning_rate_factor(self):
        """float: Multiplies the optimizer's learning rate (read-only)."""
        return self._learning_rate_factor

    @property
    def weight_decay(self):
        """float or None: Own weight decay, or None for the optimizer's (read-only)."""
        return self._weight_decay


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
            generator works too. An element may also be a `ParameterGroup`:
            parameters with their own settings.

    Attributes:
        parameters (tuple[Parameter, ...]): The parameters, in the given
            order, groups included one after another.

    Raises:
        TypeError: If `parameters` is a single Parameter (pass a tuple such
            as ``(layer.weights,)``), is not iterable, or contains anything
            that is not a Parameter.
        ValueError: If `parameters` is empty or contains the same Parameter
            object twice, also in two groups (it would be updated twice per
            step), or if a group has a weight_decay that the optimizer does
            not use. Two distinct parameters with equal values are fine.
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

        # Groups are flattened here, so the checks below, `step` and the state
        # of the subclasses see plain parameters only.
        items, parameters, groups = parameters, [], []
        for item in items:
            if isinstance(item, ParameterGroup):
                if item.weight_decay is not None and not self._uses_weight_decay:
                    raise ValueError(f"{type(self).__name__} has no weight_decay; only AdamW does")
                groups.append(item)
                parameters.extend(item.parameters)
            else:
                parameters.append(item)
        parameters = tuple(parameters)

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
        # Parameter -> its group; parameters given without a group are missing.
        self._groups = {parameter: group for group in groups for parameter in group.parameters}

    # Whether groups may have their own weight_decay; True only in AdamW.
    _uses_weight_decay = False

    def _learning_rate_for(self, parameter):
        """float: The learning rate for `parameter`, with the factor of its group."""
        group = self._groups.get(parameter)
        return self.learning_rate if group is None else self.learning_rate * group.learning_rate_factor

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
    """Stochastic gradient descent, optionally with (Nesterov) momentum.

    Without momentum (the default):

        theta <- theta - learning_rate * g

    With momentum mu, every parameter has a velocity v (zero at the start):

        v     <- mu * v + g
        theta <- theta - learning_rate * v                    (classical)
        theta <- theta - learning_rate * (g + mu * v)         (nesterov=True)

    The velocity is an exponentially weighted sum of past gradients,
    v_t = g_t + mu g_{t-1} + mu^2 g_{t-2} + ...: directions that agree from
    step to step add up (up to 1 / (1 - mu) times a single gradient, 10x for
    mu = 0.9), directions that flip sign cancel. This speeds up progress
    along shallow valleys and damps oscillation across steep ones.

    Nesterov momentum uses the velocity after the current gradient once more,
    i.e. it looks one step ahead; it is usually a little more stable.

    This is the convention of PyTorch (learning rate outside the velocity),
    so a changed learning rate acts on the next step at once.

    `momentum` may be changed between steps (a momentum schedule), even to 0
    with ``nesterov=True``: such steps are plain SGD, and the velocities are
    kept, so they continue once momentum is positive again (decayed by the
    new mu). Only the constructor rejects ``nesterov=True`` with momentum 0.

    "Stochastic" because the gradient usually comes from a random mini-batch
    and is therefore a random, unbiased estimate of the full gradient.

    Args:
        parameters (iterable of Parameter): See `Optimizer`. Checked first.
        learning_rate (float, optional): Step size eta > 0. Default 0.01.
        momentum (float, optional): mu in [0, 1). 0 is plain SGD. Default 0.
        nesterov (bool, optional): Nesterov momentum; needs momentum > 0.
            Default False.

    Attributes:
        learning_rate (float): Validated on every assignment, so it can be
            changed between steps (e.g. by a learning-rate schedule) but
            never set to an invalid value.
        momentum (float): Validated on every assignment, like
            `learning_rate`.
        nesterov (bool): Read-only.

    Raises:
        TypeError: For invalid `parameters` (see `Optimizer`), if
            `learning_rate` or `momentum` is not a real number (bools and
            strings included), or if `nesterov` is not a bool.
        ValueError: For invalid `parameters`, if `learning_rate` is not
            finite or not positive, `momentum` is not in [0, 1), or
            `nesterov` is True with momentum 0.
    """

    def __init__(self, parameters, learning_rate=0.01, momentum=0.0, nesterov=False):
        super().__init__(parameters)
        self.learning_rate = learning_rate   # through the validating setter
        self.momentum = momentum             # through the validating setter
        if not isinstance(nesterov, (bool, np.bool_)):
            raise TypeError(f"nesterov must be a bool, got {type(nesterov).__name__}")
        # Nesterov without momentum is plain SGD: almost certainly a mistake.
        if nesterov and self.momentum == 0:
            raise ValueError("nesterov momentum needs momentum > 0")
        self._nesterov = bool(nesterov)
        # Parameter -> velocity, created lazily in _update: an optimizer
        # without momentum stores no extra arrays.
        self._velocities = {}

    @property
    def learning_rate(self):
        """float: Step size eta > 0."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._learning_rate = _positive_float(value, "learning_rate")

    @property
    def momentum(self):
        """float: Momentum mu in [0, 1)."""
        return self._momentum

    @momentum.setter
    def momentum(self, value):
        self._momentum = _decay_rate(value, "momentum")

    @property
    def nesterov(self):
        """bool: Whether Nesterov momentum is used (read-only)."""
        return self._nesterov

    def _update(self, parameter):
        """Apply one SGD step to `parameter` (assignment, not in place).

        The velocity is updated only after the new value has been computed,
        so an update that raises leaves both unchanged.
        """
        if self.momentum == 0:
            _descend(parameter, _product(self._learning_rate_for(parameter), parameter.grad))
            return
        grad = parameter.grad
        velocity = self._velocities.get(parameter)
        # First step: v = mu * 0 + g = g, without allocating a zero array.
        if velocity is None:
            velocity = grad
        else:
            velocity = _product(self.momentum, velocity)
            velocity += grad
        if self.nesterov:
            step = _product(self.momentum, velocity)
            step += grad
            step *= self._learning_rate_for(parameter)
        else:
            step = _product(self._learning_rate_for(parameter), velocity)
        _descend(parameter, step)
        # Stored only after the assignment succeeded. Never modified in place:
        # after the first step it is the caller's gradient array itself.
        self._velocities[parameter] = velocity

    def __repr__(self):
        text = f"SGD(learning_rate={self.learning_rate}"
        if self.momentum != 0:
            text += f", momentum={self.momentum}"
        if self.nesterov:
            text += ", nesterov=True"
        return text + f", n_parameters={len(self.parameters)})"


class AdaGrad(Optimizer):
    """AdaGrad: divide each step by the root of the sum of all squared gradients.

    Every parameter has a sum s of its squared gradients (element by element,
    zero at the start):

        s     <- s + g**2
        theta <- theta - learning_rate * g / (sqrt(s) + epsilon)

    Elements whose gradients have been large take small steps, rarely
    active elements (sparse features) keep large ones. Because s only grows,
    the step of every element shrinks forever: with a constant gradient it
    is learning_rate / sqrt(t) in step t. This is good for convex problems
    and sparse data, but in a long neural-network training it can stop
    learning too early; RMSProp replaces the sum by a decaying average.

    The first step is learning_rate in every element (s = g**2, so the step
    is learning_rate * g / |g|), whatever the scale of the gradient.

    Args:
        parameters (iterable of Parameter): See `Optimizer`. Checked first.
        learning_rate (float, optional): Step size eta > 0. Default 0.01.
        epsilon (float, optional): Small positive number added to the root
            of the sum. Default 1e-10, as in PyTorch.

    Attributes:
        learning_rate (float): Validated on every assignment, so a
            learning-rate schedule can change it between steps.
        epsilon (float): Read-only.

    Raises:
        TypeError: For invalid `parameters` (see `Optimizer`), or if
            `learning_rate` or `epsilon` is not a real number.
        ValueError: For invalid `parameters`, or if `learning_rate` or
            `epsilon` is not finite or not positive.
    """

    def __init__(self, parameters, learning_rate=0.01, epsilon=1e-10):
        super().__init__(parameters)
        self.learning_rate = learning_rate   # through the validating setter
        self._epsilon = _positive_float(epsilon, "epsilon")
        # Parameter -> sum of squared gradients s, created lazily in _update.
        self._sums = {}

    @property
    def learning_rate(self):
        """float: Step size eta > 0."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._learning_rate = _positive_float(value, "learning_rate")

    @property
    def epsilon(self):
        """float: Added to the root of the sum (read-only)."""
        return self._epsilon

    def _update(self, parameter):
        """Apply one AdaGrad step to `parameter` (assignment, not in place).

        The sum is stored only after the new value has been assigned, so an
        update that raises leaves both unchanged.
        """
        grad = parameter.grad
        total = self._sums.get(parameter)
        # First step: s = 0 + g**2, without a zero array. The old sum is added
        # to the new array; the stored one is never modified.
        new_total = _product(grad, grad)
        if total is not None:
            new_total += total
        _descend(parameter, _adaptive_step(self._learning_rate_for(parameter), grad, new_total, self.epsilon))
        self._sums[parameter] = new_total

    def __repr__(self):
        return (f"AdaGrad(learning_rate={self.learning_rate}, epsilon={self.epsilon}, "
                f"n_parameters={len(self.parameters)})")


class RMSProp(Optimizer):
    """RMSProp: divide each step by a running root mean square of the gradient.

    Every parameter has a running average s of the squared gradient (element
    by element, zero at the start):

        s     <- rho * s + (1 - rho) * g**2
        theta <- theta - learning_rate * g / (sqrt(s) + epsilon)

    sqrt(s) is the typical size of each element's recent gradients, so every
    element takes a step of about `learning_rate`, whatever the scale of its
    gradient: steep directions are slowed down, flat ones sped up. With
    rho close to 1 the average remembers about 1 / (1 - rho) steps
    (100 for rho = 0.99).

    epsilon (outside the square root, as in PyTorch) keeps the step finite
    where the gradient has been 0. The first step is large: s = (1 - rho) g**2,
    so the step is about learning_rate / sqrt(1 - rho) (10x for rho = 0.99),
    as in PyTorch; Adam corrects this with its bias correction.

    Args:
        parameters (iterable of Parameter): See `Optimizer`. Checked first.
        learning_rate (float, optional): Step size eta > 0. Default 0.01.
        rho (float, optional): Decay rate of the average, in [0, 1).
            Default 0.99.
        epsilon (float, optional): Small positive number added to the root
            mean square. Default 1e-8.

    Attributes:
        learning_rate (float): Validated on every assignment, so a
            learning-rate schedule can change it between steps.
        rho (float): Read-only.
        epsilon (float): Read-only.

    Raises:
        TypeError: For invalid `parameters` (see `Optimizer`), or if
            `learning_rate`, `rho` or `epsilon` is not a real number.
        ValueError: For invalid `parameters`, if `learning_rate` or
            `epsilon` is not finite or not positive, or `rho` is not in
            [0, 1).
    """

    def __init__(self, parameters, learning_rate=0.01, rho=0.99, epsilon=1e-8):
        super().__init__(parameters)
        self.learning_rate = learning_rate   # through the validating setter
        self._rho = _decay_rate(rho, "rho")
        self._epsilon = _positive_float(epsilon, "epsilon")
        # Parameter -> running average s, created lazily in _update.
        self._averages = {}

    @property
    def learning_rate(self):
        """float: Step size eta > 0."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._learning_rate = _positive_float(value, "learning_rate")

    @property
    def rho(self):
        """float: Decay rate of the running average, in [0, 1) (read-only)."""
        return self._rho

    @property
    def epsilon(self):
        """float: Added to the root mean square (read-only)."""
        return self._epsilon

    def _update(self, parameter):
        """Apply one RMSProp step to `parameter` (assignment, not in place).

        The average is stored only after the new value has been assigned,
        so an update that raises leaves both unchanged.
        """
        grad = parameter.grad
        average = self._averages.get(parameter)
        # First step: s = rho * 0 + (1 - rho) g**2, without a zero array.
        new_average = _product(grad, grad)
        new_average *= 1 - self.rho
        if average is not None:
            new_average += self.rho * average
        _descend(parameter, _adaptive_step(self._learning_rate_for(parameter), grad, new_average, self.epsilon))
        self._averages[parameter] = new_average

    def __repr__(self):
        return (f"RMSProp(learning_rate={self.learning_rate}, rho={self.rho}, "
                f"epsilon={self.epsilon}, n_parameters={len(self.parameters)})")


class Adam(Optimizer):
    """Adam: momentum and RMSProp together, with bias correction.

    Every parameter has two running averages (element by element, zero at
    the start) and its own step count t:

        t     <- t + 1
        m     <- beta1 * m + (1 - beta1) * g            first moment (mean)
        s     <- beta2 * s + (1 - beta2) * g**2         second moment
        m_hat =  m / (1 - beta1**t)                     bias correction
        s_hat =  s / (1 - beta2**t)
        theta <- theta - learning_rate * m_hat / (sqrt(s_hat) + epsilon)

    m smooths the direction like momentum, s scales every element like
    RMSProp. Because both averages start at zero, they are too small in the
    first steps (after one step m = (1 - beta1) g, a tenth of g for
    beta1 = 0.9); dividing by 1 - beta**t removes exactly this bias, so the
    first step is about learning_rate in every element. The step count is
    stored per parameter, together with m and s, so an update that raises
    leaves the whole state of that parameter unchanged.

    Same conventions as PyTorch (epsilon outside the square root), so the
    results can be compared with it.

    Args:
        parameters (iterable of Parameter): See `Optimizer`. Checked first.
        learning_rate (float, optional): Step size eta > 0. Default 0.001.
        beta1 (float, optional): Decay rate of the first moment, in [0, 1).
            Default 0.9.
        beta2 (float, optional): Decay rate of the second moment, in [0, 1).
            Default 0.999.
        epsilon (float, optional): Small positive number added to the root
            of the second moment. Default 1e-8.

    Attributes:
        learning_rate (float): Validated on every assignment, so a
            learning-rate schedule can change it between steps.
        beta1 (float): Read-only.
        beta2 (float): Read-only.
        epsilon (float): Read-only.

    Raises:
        TypeError: For invalid `parameters` (see `Optimizer`), or if
            `learning_rate`, `beta1`, `beta2` or `epsilon` is not a real
            number.
        ValueError: For invalid `parameters`, if `learning_rate` or
            `epsilon` is not finite or not positive, or `beta1` or `beta2`
            is not in [0, 1).
    """

    def __init__(self, parameters, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(parameters)
        self.learning_rate = learning_rate   # through the validating setter
        self._beta1 = _decay_rate(beta1, "beta1")
        self._beta2 = _decay_rate(beta2, "beta2")
        self._epsilon = _positive_float(epsilon, "epsilon")
        # Parameter -> (m, s, t), created lazily in _update and stored as one
        # tuple, so the three values always change together.
        self._states = {}

    @property
    def learning_rate(self):
        """float: Step size eta > 0."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._learning_rate = _positive_float(value, "learning_rate")

    # Read-only: the bias correction 1 - beta**t assumes the same beta in
    # all t steps.
    @property
    def beta1(self):
        """float: Decay rate of the first moment, in [0, 1) (read-only)."""
        return self._beta1

    @property
    def beta2(self):
        """float: Decay rate of the second moment, in [0, 1) (read-only)."""
        return self._beta2

    @property
    def epsilon(self):
        """float: Added to the root of the second moment (read-only)."""
        return self._epsilon

    def _direction(self, parameter):
        """Return ``(direction, state)`` for one Adam step; changes nothing.

        The step is ``learning_rate * direction``; `state` is the new
        (m, s, t). The caller assigns the value and only then stores the
        state, so an update that raises leaves both unchanged. Shared with
        `AdamW`, which adds its decay to the same direction.
        """
        grad = parameter.grad
        state = self._states.get(parameter)
        m = _product(1 - self.beta1, grad)
        s = _product(grad, grad)
        s *= 1 - self.beta2
        t = 1
        if state is not None:                # first step: averages start at 0
            old_m, old_s, old_t = state
            scratch = _product(self.beta1, old_m)
            m += scratch
            s += np.multiply(self.beta2, old_s, out=scratch)
            t = old_t + 1
        direction = np.divide(m, 1 - self.beta1**t, out=np.empty_like(m))                 # m_hat
        root = np.divide(s, 1 - self.beta2**t, out=scratch if state is not None else np.empty_like(s))
        np.sqrt(root, out=root)                                                           # sqrt(s_hat)
        root += self.epsilon
        direction /= root
        return direction, (m, s, t)

    def _update(self, parameter):
        """Apply one Adam step to `parameter` (assignment, not in place)."""
        direction, state = self._direction(parameter)
        direction *= self._learning_rate_for(parameter)
        _descend(parameter, direction)
        self._states[parameter] = state

    def __repr__(self):
        return (f"Adam(learning_rate={self.learning_rate}, beta1={self.beta1}, "
                f"beta2={self.beta2}, epsilon={self.epsilon}, "
                f"n_parameters={len(self.parameters)})")


class AdamW(Adam):
    """AdamW: Adam with decoupled weight decay.

    The Adam step plus a pull of every parameter towards zero, both computed
    from the old value and applied in one assignment:

        theta <- theta - learning_rate * (adam_direction + weight_decay * theta)

    where adam_direction = m_hat / (sqrt(s_hat) + epsilon) is computed exactly
    as in `Adam`. With weight_decay = 0 this is Adam.

    Why not L2 regularization in the gradient: adding weight_decay * theta to
    g sends it through Adam's averages and divides it by sqrt(s_hat), so
    parameters with large gradients would be regularized less. Decoupled
    decay shrinks every parameter by the same fraction learning_rate *
    weight_decay per step, independent of its gradient (Loshchilov and
    Hutter). Same convention as PyTorch (decay multiplied by learning_rate).

    The decay applies to every parameter given, biases included. To exclude
    the biases, put them into a `ParameterGroup` with ``weight_decay=0.0``.

    Args:
        parameters (iterable of Parameter): See `Optimizer`. Checked first.
        learning_rate, beta1, beta2, epsilon: See `Adam`.
        weight_decay (float, optional): lambda >= 0. Default 0.01, as in
            PyTorch.

    Attributes:
        learning_rate (float): Validated on every assignment.
        beta1, beta2, epsilon (float): Read-only, see `Adam`.
        weight_decay (float): Read-only.

    Raises:
        TypeError: As `Adam`, or if `weight_decay` is not a real number.
        ValueError: As `Adam`, or if `weight_decay` is not finite or
            negative.
    """

    def __init__(self, parameters, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8,
                 weight_decay=0.01):
        super().__init__(parameters, learning_rate, beta1, beta2, epsilon)
        self._weight_decay = _non_negative_float(weight_decay, "weight_decay")  # 0 is exactly Adam

    @property
    def weight_decay(self):
        """float: Decay rate lambda >= 0 (read-only)."""
        return self._weight_decay


    _uses_weight_decay = True

    def _weight_decay_for(self, parameter):
        """float: The weight decay for `parameter`: that of its group, if it has one."""
        group = self._groups.get(parameter)
        if group is None or group.weight_decay is None:
            return self.weight_decay
        return group.weight_decay

    def _update(self, parameter):
        """Apply one AdamW step to `parameter` (assignment, not in place).

        The decay is computed from the old value, in the same assignment as
        the Adam step; the state is stored only after the assignment.
        """
        direction, state = self._direction(parameter)
        direction += self._weight_decay_for(parameter) * parameter.value
        direction *= self._learning_rate_for(parameter)
        _descend(parameter, direction)
        self._states[parameter] = state

    def __repr__(self):
        return (f"AdamW(learning_rate={self.learning_rate}, beta1={self.beta1}, "
                f"beta2={self.beta2}, epsilon={self.epsilon}, "
                f"weight_decay={self.weight_decay}, n_parameters={len(self.parameters)})")
