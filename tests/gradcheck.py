"""Finite-difference gradient checking (test-only helper, not part of mlkit).

Every analytic gradient in mlkit (activations, losses, layers, whole
networks) is verified against a numerical estimate computed from function
values alone, without any derivation. If the two agree, the derivation and
its implementation are almost certainly right.

The estimate uses the central difference

    df/dx_i  ~  (f(x + eps*e_i) - f(x - eps*e_i)) / (2*eps)

where ``e_i`` is the i-th unit vector: exactly one element is perturbed at a
time. Its truncation error is ``eps^2 / 6 * f'''`` (the even Taylor terms
cancel) and its rounding error is about ``u * |f| / eps`` with the unit
roundoff ``u ~ 1.1e-16``. Balancing the two gives an optimal
``eps ~ u^(1/3) ~ 5e-6``; the default ``1e-5`` sits at that optimum and
typically yields relative errors of 1e-10 ... 1e-11.

Use it only where f is smooth. Near kinks (ReLU at 0, MAE at 0, hinge at
margin 1) the finite difference straddles the kink and legitimately disagrees
with the analytic sub-gradient.

Full derivations: docs/chapters/gradient_checking.tex.
"""

import numpy as np


def _evaluate(scalar_function, point):
    """Call ``scalar_function(point)`` and return the result as a Python float.

    Args:
        scalar_function (Callable[[np.ndarray], float]): Function to evaluate.
        point (np.ndarray): Argument passed to the function unchanged.

    Returns:
        float: The function value.

    Raises:
        ValueError: If the function returns anything other than a single
            number (e.g. an array of shape (1,) or (N,)). Accepting a
            length-1 array would hide a forgotten ``np.sum``/``np.mean``.
    """
    value = np.asarray(scalar_function(point), dtype=np.float64)
    if value.ndim != 0:
        raise ValueError(
            f"scalar_function must return a scalar, got an array of shape {value.shape}"
        )
    return float(value)


def numerical_gradient(scalar_function, input_array, epsilon=1e-5):
    """Estimate the gradient of a scalar function by central differences.

    For every element ``x[i]`` of the input (any shape, visited with
    ``np.ndindex``) the function is evaluated twice, with only that element
    moved to ``x[i] + epsilon`` and to ``x[i] - epsilon``; then the element is
    restored before the next one is perturbed. Hence

        grad[i] = (f(x + eps*e_i) - f(x - eps*e_i)) / (2*eps)

    which costs ``2 * x.size`` function evaluations. Perturbing all elements
    at once would instead give the directional derivative along (1, ..., 1),
    i.e. the *sum* of all partial derivatives.

    The perturbation is absolute (the same ``epsilon`` for every element), so
    inputs should be of order 1, which is the case in all mlkit tests.

    Implementation notes:

    * The input is copied into a private float64 array. Besides protecting
      the caller's data, the conversion matters: in an integer array
      ``1 + 1e-5`` would be truncated to 1 and ``1 - 1e-5`` to 0.
    * The function receives a *read-only view* of the working array, so a
      function that modifies its argument in place raises instead of
      silently corrupting the following evaluations. The view's contents
      change between calls, so the function must not keep a reference to it.

    Args:
        scalar_function (Callable[[np.ndarray], float]): Receives an array with
            the shape of `input_array` and returns a single number (Python
            float or int, NumPy scalar, or 0-d array).
        input_array (array_like): Point at which the gradient is estimated
            (any shape, including 0-d and empty). Never modified.
        epsilon (float, optional): Perturbation size, positive and finite.
            Default 1e-5 (see the module docstring for why).

    Returns:
        np.ndarray: New float64 array with the shape of `input_array`.

    Raises:
        ValueError: If `epsilon` is not positive and finite, if
            `scalar_function` returns a non-scalar, or (raised by NumPy) if it
            tries to modify its argument in place.

    Example:
        >>> numerical_gradient(lambda x: np.sum(x ** 2), [1.0, 2.0, 3.0])
        array([2., 4., 6.])   # up to ~1e-10
    """
    if not (np.isfinite(epsilon) and epsilon > 0):
        raise ValueError(f"epsilon must be positive and finite, got {epsilon}")

    point = np.array(input_array, dtype=np.float64)  # private copy, always float64
    read_only_point = point.view()
    read_only_point.flags.writeable = False
    gradient = np.zeros_like(point)

    for index in np.ndindex(point.shape):
        original_value = point[index]

        point[index] = original_value + epsilon
        value_plus = _evaluate(scalar_function, read_only_point)

        point[index] = original_value - epsilon
        value_minus = _evaluate(scalar_function, read_only_point)

        point[index] = original_value  # restore before the next element
        gradient[index] = (value_plus - value_minus) / (2.0 * epsilon)

    return gradient


def check_activation_gradient(activation, input_array, random_generator, epsilon=1e-5):
    """Relative error between ``activation.backward`` and finite differences.

    An activation maps an array to an array, but `numerical_gradient` needs a
    scalar function. The surrogate loss

        L(x) = sum(f(x) * g)        (g fixed, random)

    has ``dL/dy = g``, so by the chain rule ``dL/dx`` must equal
    ``activation.backward(g)``. A random ``g`` (rather than all ones) also
    exposes errors that only show up when the upstream gradient differs
    between elements, e.g. a softmax Jacobian applied transposed, or a
    backward that ignores ``g``.

    Note:
        The finite differences run ``forward`` many times, so the
        activation's cache ends in the state of the last perturbed call. Run
        ``forward`` again before reusing the activation.

    Args:
        activation (Activation): Object with ``forward`` and ``backward``.
        input_array (array_like): Test point. Keep it away from kinks
            (e.g. x = 0 for ReLU), where finite differences disagree with the
            analytic sub-gradient legitimately.
        random_generator (np.random.Generator): Source of ``g``.
        epsilon (float, optional): Perturbation size. Default 1e-5.

    Returns:
        float: `relative_error` between the analytic and numerical gradients.
    """
    point = np.array(input_array, dtype=np.float64)
    upstream_grad = random_generator.normal(size=point.shape)

    activation.forward(point.copy())  # copy: the activation may cache its input
    analytic_grad = activation.backward(upstream_grad)

    def surrogate_loss(perturbed_input):
        return np.sum(activation.forward(perturbed_input) * upstream_grad)

    return relative_error(analytic_grad, numerical_gradient(surrogate_loss, point, epsilon))


def check_loss_gradient(loss, y_true, y_pred, epsilon=1e-5):
    """Relative error between ``loss.gradient`` and finite differences.

    A loss is already a scalar function of ``y_pred`` (for fixed targets), so
    no surrogate is needed: ``loss.value(y_true, .)`` is differentiated
    numerically and compared with ``loss.gradient(y_true, y_pred)``. This
    also verifies the averaging convention: a gradient that forgets (or
    doubles) the factor ``1/n`` gives a relative error far above any
    tolerance.

    Args:
        loss (Loss): Object with ``value`` and ``gradient``.
        y_true (array_like): Targets, passed unchanged to both methods.
        y_pred (array_like): Test point. Keep it away from kinks (MAE at
            zero residual, Huber at ``|r| = delta``, hinge at margin 0) and
            from the probability clipping bounds of the cross-entropies.
        epsilon (float, optional): Perturbation size. Default 1e-5.

    Returns:
        float: `relative_error` between the analytic and numerical gradients.
    """
    point = np.array(y_pred, dtype=np.float64)
    analytic_grad = loss.gradient(y_true, point)
    numerical_grad = numerical_gradient(lambda p: loss.value(y_true, p), point, epsilon)
    return relative_error(analytic_grad, numerical_grad)


def check_parameter_gradient(scalar_function, parameter, epsilon=1e-5):
    """Relative error between ``parameter.grad`` and finite differences.

    `scalar_function` takes no arguments: it recomputes the loss from the
    parameter's *current* value (typically ``lambda: loss.value(y, net(X))``
    for a network that reads ``parameter.value`` in its forward pass). Each
    element of ``parameter.value`` is perturbed by assigning a new array
    (the stored value is read-only), and the original value is restored in a
    ``finally`` block, also when `scalar_function` raises.

    Compute ``parameter.grad`` (forward and backward) *before* calling this:
    the gradient is read first and compared afterwards.

    Args:
        scalar_function (Callable[[], float]): Zero-argument function that
            returns the loss for the parameter's current value.
        parameter (Parameter): Parameter whose ``grad`` is checked.
        epsilon (float, optional): Perturbation size. Default 1e-5.

    Returns:
        float: `relative_error` between ``parameter.grad`` and the numerical
        gradient.

    Raises:
        ValueError: If ``parameter.grad`` is None (backward was not run).
    """
    if parameter.grad is None:
        raise ValueError(f"{parameter.name}.grad is None; run forward and backward first")
    analytic_grad = parameter.grad
    original_value = parameter.value

    def loss_at(candidate_value):
        parameter.value = candidate_value
        return scalar_function()

    try:
        numerical_grad = numerical_gradient(loss_at, original_value, epsilon)
    finally:
        parameter.value = original_value
    return relative_error(analytic_grad, numerical_grad)


def check_network_gradients(layers, loss, inputs, targets, epsilon=1e-5):
    """Check every gradient of a whole network against finite differences.

    The network is the sequence `layers` applied in order (each with
    ``forward``/``backward``; layers with trainable parameters expose them as
    ``parameters``). The function

    1. runs ``forward`` through all layers, ``loss.gradient`` and ``backward``
       through the layers in reverse order, which stores every
       ``parameter.grad`` and gives ``dL/dX``;
    2. compares ``dL/dX`` with the numerical gradient of
       ``X -> loss.value(targets, network(X))``;
    3. compares every ``parameter.grad`` with the numerical gradient of the
       loss with respect to that parameter (`check_parameter_gradient`,
       which restores every value).

    This checks the composition: the chain rule across layers, the shapes
    passed between them and the averaging convention (a layer that also
    divides by the batch size is caught).

    Args:
        layers (Sequence): Layers in forward order.
        loss (Loss): Loss with ``value`` and ``gradient``.
        inputs (array_like): Batch ``X``.
        targets (array_like): Targets passed unchanged to the loss.
        epsilon (float, optional): Perturbation size. Default 1e-5.

    Returns:
        dict[str, float]: Relative errors keyed ``"input"`` and
        ``"<layer index>.<parameter name>"``, e.g. ``"0.weights"``.
    """
    inputs = np.array(inputs, dtype=np.float64)

    def network_loss(network_inputs):
        output = network_inputs
        for layer in layers:
            output = layer.forward(output)
        return loss.value(targets, output)

    output = inputs.copy()
    for layer in layers:
        output = layer.forward(output)
    gradient = loss.gradient(targets, output)
    for layer in reversed(layers):
        gradient = layer.backward(gradient)

    errors = {"input": relative_error(gradient, numerical_gradient(network_loss, inputs, epsilon))}
    for index, layer in enumerate(layers):
        for parameter in getattr(layer, "parameters", ()):
            errors[f"{index}.{parameter.name}"] = check_parameter_gradient(
                lambda: network_loss(inputs), parameter, epsilon)
    return errors


def relative_error(analytic_grad, numerical_grad, floor=1e-12):
    """Scale-independent distance between two gradients.

        rel = ||a - n||_2 / max(||a||_2 + ||n||_2, floor)

    Arrays of any shape are treated as one long vector (Frobenius norm).

    Properties (proofs in docs/chapters/gradient_checking.tex):

    * ``0 <= rel <= 1`` by the triangle inequality. ``rel = 0`` iff the
      gradients are equal; ``rel = 1`` if exactly one of them is zero or they
      point in opposite directions.
    * Symmetric in its arguments and invariant to scaling both by the same
      positive factor, so one threshold works for gradients of any magnitude.
    * Unlike an element-wise ``|a_i - n_i| / |a_i|`` it does not explode when
      some ``a_i`` is zero.
    * The ``floor`` only takes effect when both gradients are essentially
      zero; then it turns ``0 / 0`` into ``0`` (``max`` rather than ``+ floor``
      leaves every other result untouched).

    Rough guide for float64: below 1e-7 good, around 1e-5 suspicious, above
    1e-3 almost certainly a bug.

    Args:
        analytic_grad (array_like): Gradient from backpropagation.
        numerical_grad (array_like): Gradient from `numerical_gradient`.
        floor (float, optional): Positive finite lower bound of the
            denominator. Default 1e-12.

    Returns:
        float: The relative error. NaN if either gradient contains NaN or
        infinity (silently, without a RuntimeWarning), so always assert with
        ``error < tolerance``, which fails for NaN, never with
        ``not error > tolerance``, which would pass.

    Raises:
        ValueError: If the shapes differ (NumPy would otherwise broadcast,
            e.g. (3,) against (3, 1) into (3, 3), and return a meaningless
            number) or `floor` is not positive and finite.
    """
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be positive and finite, got {floor}")
    analytic_grad = np.asarray(analytic_grad, dtype=np.float64)
    numerical_grad = np.asarray(numerical_grad, dtype=np.float64)
    if analytic_grad.shape != numerical_grad.shape:
        raise ValueError(
            f"gradient shapes differ: analytic {analytic_grad.shape}, "
            f"numerical {numerical_grad.shape}"
        )

    # inf - inf and inf / inf are NaN; they mean "not comparable", which the
    # NaN result already says, so the RuntimeWarning is suppressed.
    with np.errstate(invalid="ignore"):
        difference_norm = np.linalg.norm(analytic_grad - numerical_grad)
        scale = np.linalg.norm(analytic_grad) + np.linalg.norm(numerical_grad)
        # A NaN or inf in either gradient already makes the numerator NaN or
        # inf, so the result is NaN whatever the floor.
        return float(difference_norm / np.maximum(scale, floor))
