"""Training loop: fit a network, evaluate it, predict with it.

    rng = np.random.default_rng(0)
    network = Network([Dense(784, 128, random_generator=rng), ReLU(),
                       Dense(128, 10, random_generator=rng), Softmax()])
    loss = SparseCategoricalCrossentropy()
    optimizer = SGD(network.parameters, learning_rate=0.1)

    history = fit(network, loss, optimizer, X_train, y_train,
                  epochs=10, batch_size=64, random_generator=rng,
                  validation_data=(X_test, y_test), metrics={"accuracy": accuracy})
    history["val_accuracy"][-1]                     # accuracy after the last epoch
    probabilities = predict(network, X_new)

Plain functions, not methods: the loop only combines objects that already
exist (network, loss, optimizer, `iterate_minibatches`). The estimator
facade (`MLPClassifier`) will call `fit` later.

Math: docs/chapters/training.tex.
"""

import math

import numpy as np

from mlkit._validation import positive_int
from mlkit.data import _check_generator, _check_same_length, iterate_minibatches


def predict(network, X, batch_size=1024):
    """Network output for every row of `X`, computed in batches.

    Runs with ``training=False`` and never shuffles, so the outputs are in
    the order of the input rows. Every row passes through the network
    independently of the other rows of its batch, so the result does not
    depend on `batch_size`; only the memory of one forward pass does.

    Args:
        network (Network): The network (any object with
            ``forward(X, training)``).
        X (array_like): Inputs, shape (N, ...), N >= 1. Converted and
            checked by the first layer.
        batch_size (int, optional): Rows per forward pass. Default 1024.

    Returns:
        np.ndarray: New array with the outputs of all rows, e.g. shape
        (N, K) for a classifier.

    Raises:
        TypeError: If `batch_size` is not an integer (or, from a layer, `X`
            does not contain real numbers).
        ValueError: If `batch_size` is not positive or `X` has no rows (or,
            from a layer, a shape does not fit).
    """
    batch_size = positive_int(batch_size, "batch_size")
    X = np.asarray(X)
    # np.concatenate of no outputs would raise an unclear error.
    if X.ndim == 0 or len(X) == 0:
        raise ValueError(f"predict needs at least one sample, got X of shape {X.shape}")
    outputs = [network.forward(X[start:start + batch_size], training=False)
               for start in range(0, len(X), batch_size)]
    return np.concatenate(outputs, axis=0)


def evaluate(network, loss, X, y, *, metrics=None, batch_size=1024):
    """Loss and metrics of the network on a data set, without training.

    The loss is computed once on all outputs. Because a loss is a mean over
    samples, this equals the mean of the batch losses weighted by batch
    size; metrics such as ROC-AUC are not means and need all outputs at
    once anyway. Nothing changes in the network: no backward pass, and no
    gradient is touched.

    Args:
        network (Network): The network.
        loss (Loss): Loss whose ``value(y, outputs)`` is reported.
        X (array_like): Inputs, shape (N, ...), N >= 1.
        y (array_like): Targets in the form `loss` expects.
        metrics (dict[str, callable] or None, optional): Name -> function
            ``f(y_true, y_pred) -> float``, e.g. ``{"accuracy": accuracy}``.
            Default None (loss only).
        batch_size (int, optional): Passed to `predict`. Default 1024.

    Returns:
        dict[str, float]: ``{"loss": ..., name: ...}``, the loss first and
        then every metric in the order of `metrics`.

    Raises:
        TypeError, ValueError: For invalid arguments (see `predict`,
            `_check_metrics`, and the loss and metric functions, which
            check the targets).
    """
    metrics = _check_metrics(metrics)
    outputs = predict(network, X, batch_size)
    results = {"loss": loss.value(y, outputs)}
    for name, metric in metrics.items():
        results[name] = metric(y, outputs)
    return results


def fit(network, loss, optimizer, X, y, *, epochs, batch_size=32, random_generator,
        validation_data=None, metrics=None, verbose=False):
    """Train the network with mini-batch gradient descent.

    One epoch: ``iterate_minibatches`` draws a new order, and for every batch

        outputs = network.forward(X_batch, training=True)
        network.backward(loss.gradient(y_batch, outputs))
        optimizer.step()

    The loss value and its gradient are computed from the same outputs,
    before the step. The training loss of an epoch is the mean of the batch
    losses weighted by batch size, so a smaller last batch does not count
    as a full one. These losses are measured while the weights change, so
    they lag behind the final weights; `evaluate` gives the loss of the
    weights after the epoch.

    Every argument is checked before the first step, so a mistake does not
    show up after minutes of training.

    Args:
        network (Network): The network to train (its parameters change).
        loss (Loss): Loss to minimize.
        optimizer (Optimizer): Built on ``network.parameters``.
        X (array_like): Training inputs, shape (N, ...), N >= 1.
        y (array_like): Training targets, N rows, in the form `loss`
            expects.
        epochs (int): Number of passes over the data, >= 1.
        batch_size (int, optional): Rows per gradient step. Default 32.
        random_generator (np.random.Generator): Shuffles every epoch.
            Required: training without shuffling is rarely what one wants.
        validation_data (tuple or None, optional): ``(X_val, y_val)``,
            evaluated with `evaluate` after every epoch. Default None.
        metrics (dict[str, callable] or None, optional): As in `evaluate`;
            computed on the validation data only (on the training data they
            would cost a second pass every epoch). Default None.
        verbose (bool, optional): Print one line per epoch. Default False.

    Returns:
        dict[str, list[float]]: The history, one value per epoch:
        ``"loss"``, and with validation data ``"val_loss"`` and
        ``"val_<name>"`` for every metric.

    Raises:
        TypeError: If `random_generator` is not a ``np.random.Generator``,
            `verbose` is not a bool, an integer argument is not an integer,
            or for invalid `validation_data` or `metrics`.
        ValueError: If `epochs` or `batch_size` is not positive, X has no
            rows, X and y (or X_val and y_val) differ in length, or metrics
            are given without validation data.
        RuntimeError: If the loss of a batch is NaN or infinite (usually a
            too large learning rate); the message contains the losses of the
            epochs before. Overflow warnings of such a run are suppressed in
            favor of this error.
    """
    # batch_size is checked by the first iterate_minibatches call, before it
    # draws a permutation and before the first step; no second check here.
    epochs = positive_int(epochs, "epochs")
    _check_generator(random_generator)
    if not isinstance(verbose, (bool, np.bool_)):
        raise TypeError(f"verbose must be a bool, got {type(verbose).__name__}")
    X, y = _check_same_length(X, y)
    if len(X) == 0:
        raise ValueError("fit needs at least one training sample")
    validation_data = _check_validation_data(validation_data)
    metrics = _check_metrics(metrics)
    # Metrics are computed on the validation data only; without it they
    # would be silently ignored.
    if metrics and validation_data is None:
        raise ValueError("metrics are computed on validation_data; pass validation_data or drop metrics")

    history = {"loss": []}
    if validation_data is not None:
        history["val_loss"] = []
        for name in metrics:
            history[f"val_{name}"] = []

    for epoch in range(epochs):
        total, n_seen = 0.0, 0
        for X_batch, y_batch in iterate_minibatches(X, y, batch_size, random_generator=random_generator):
            # A diverging run overflows to inf and then NaN. Overflow and
            # invalid operations are not warned about here; the loss check
            # below reports them as one clear error instead.
            with np.errstate(over="ignore", invalid="ignore"):
                outputs = network.forward(X_batch, training=True)
                batch_loss = loss.value(y_batch, outputs)
                # Checked every batch: NaN weights would otherwise train on
                # silently until the end.
                if not math.isfinite(batch_loss):
                    raise RuntimeError(
                        f"training diverged in epoch {epoch + 1}: the batch loss is {batch_loss}; "
                        f"try a smaller learning rate (losses of the epochs before: {history['loss']})"
                    )
                network.backward(loss.gradient(y_batch, outputs))
                optimizer.step()
            # value * n_b, summed and divided by N: the weighted mean
            # sum (n_b / N) L_b, the loss of the whole epoch.
            total += batch_loss * len(X_batch)
            n_seen += len(X_batch)
        history["loss"].append(total / n_seen)

        if validation_data is not None:
            results = evaluate(network, loss, *validation_data, metrics=metrics)
            for name, value in results.items():
                history[f"val_{name}"].append(value)

        if verbose:
            print(_format_epoch(epoch + 1, epochs, history))

    return history


def _check_metrics(metrics):
    """Return `metrics` as a new dict (empty for None), or raise.

    The copy means that changing the caller's dict later does not change
    what is computed.

    Args:
        metrics (dict[str, callable] or None): Name -> metric function.

    Returns:
        dict[str, callable]: A new dict.

    Raises:
        TypeError: If `metrics` is not a dict or None (e.g. the list
            ``[accuracy]``), a name is not a str, or a value is not callable
            (e.g. ``accuracy(y, p)`` instead of ``accuracy``).
        ValueError: If a name is "loss": it would overwrite the loss.
    """
    if metrics is None:
        return {}
    if not isinstance(metrics, dict):
        raise TypeError(
            f"metrics must be a dict of name -> function, e.g. {{'accuracy': accuracy}}, "
            f"got {type(metrics).__name__}"
        )
    for name, metric in metrics.items():
        if not isinstance(name, str):
            raise TypeError(f"metric names must be str, got {type(name).__name__}")
        if name == "loss":
            raise ValueError("'loss' is reserved for the loss; choose another metric name")
        if not callable(metric):
            raise TypeError(f"metric '{name}' must be a function, got {type(metric).__name__}")
    return dict(metrics)


def _check_validation_data(validation_data):
    """Return ``(X_val, y_val)`` as arrays of equal length, or None, or raise.

    The lengths are checked here, before training: the loss would only
    notice them after the first epoch.

    Args:
        validation_data (tuple, list or None): ``(X_val, y_val)``.

    Returns:
        tuple[np.ndarray, np.ndarray] or None: X_val as float64, y_val with
        its dtype (see `mlkit.data._check_same_length`).

    Raises:
        TypeError: If `validation_data` is not None or a tuple/list of
            exactly two elements, or X_val does not contain real numbers.
        ValueError: If X_val and y_val have different lengths or no rows.
    """
    if validation_data is None:
        return None
    if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
        raise TypeError("validation_data must be a pair (X_val, y_val)")
    X_val, y_val = _check_same_length(*validation_data)
    if len(X_val) == 0:
        raise ValueError("validation_data needs at least one sample")
    return X_val, y_val


def _format_epoch(epoch, epochs, history):
    """One line of progress, e.g. ``epoch  3/10  loss 0.2841  val_loss 0.3012``.

    The epoch number is padded to the width of `epochs`, so the columns of
    consecutive lines stay aligned.

    Args:
        epoch (int): The epoch just finished, 1-based.
        epochs (int): Total number of epochs.
        history (dict[str, list[float]]): Every entry has a value for this
            epoch.

    Returns:
        str: The line, without a newline.
    """
    values = "  ".join(f"{name} {values[-1]:.4f}" for name, values in history.items())
    return f"epoch {epoch:>{len(str(epochs))}}/{epochs}  {values}"
