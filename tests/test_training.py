"""Tests of src/mlkit/neural_network/training.py (predict, evaluate, fit).

Sections:
    1. predict: equal to one forward pass, independent of the batch size.
    2. evaluate: loss and metrics, nothing changes in the network.
    3. fit against a hand-written reference loop (order, weighting, updates).
    4. fit: history, validation, reproducibility, learning.
    5. Divergence: a clear error, raised in the batch where it happens.
    6. verbose and the progress line.
    7. Validation: every invalid argument raises before the first step.
    8. Arguments are never modified.
    9. DataLoader in fit, evaluate and predict; memory of predict.
"""

import tracemalloc

import numpy as np
import pytest

from mlkit.data import DataLoader, train_test_split
from mlkit.losses import MSE, SparseCategoricalCrossentropy
from mlkit.metrics import accuracy, confusion_matrix
from mlkit.neural_network.activations import ReLU, Softmax, Tanh
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network
from mlkit.neural_network.training import _check_metrics, _format_epoch, evaluate, fit, predict
from mlkit.optimizers import SGD


def rng(seed=0):
    return np.random.default_rng(seed)


def classifier(seed=0, hidden=8):
    g = rng(seed)
    return Network([Dense(2, hidden, random_generator=g), Tanh(), Dense(hidden, 3, random_generator=g), Softmax()])


def regressor(seed=0):
    g = rng(seed)
    return Network([Dense(3, 4, random_generator=g), ReLU(), Dense(4, 2, random_generator=g)])


def blobs(n_samples=300, seed=1):
    g = rng(seed)
    centers = np.array([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])
    labels = g.integers(0, 3, size=n_samples)
    return centers[labels] + g.normal(size=(n_samples, 2)), labels


def regression_data(n_samples=37, seed=2):
    g = rng(seed)
    X = g.normal(size=(n_samples, 3))
    return X, np.tanh(X @ g.normal(size=(3, 2)))


def weights(network):
    return [parameter.value.copy() for parameter in network.parameters]


def assert_same_weights(first, second):
    for a, b in zip(weights(first), weights(second), strict=True):
        np.testing.assert_array_equal(a, b)


class Spy:
    """Identity layer that records the `training` flag and the batch sizes."""

    def __init__(self):
        self.parameters = ()
        self.calls = []

    def forward(self, X, training=False):
        self.calls.append((bool(training), len(X)))
        return np.asarray(X, dtype=np.float64)

    def backward(self, upstream_grad):
        return upstream_grad


class CountingSGD(SGD):
    def __init__(self, parameters, learning_rate=0.01):
        super().__init__(parameters, learning_rate)
        self.steps = 0

    def step(self):
        super().step()
        self.steps += 1


class LossFailingAt:
    """MSE whose value is `bad` from the `call`-th value() on (1-based)."""

    def __init__(self, call, bad=np.nan):
        self.mse = MSE()
        self.call = call
        self.bad = bad
        self.calls = 0

    def value(self, y_true, y_pred):
        self.calls += 1
        return self.bad if self.calls >= self.call else self.mse.value(y_true, y_pred)

    def gradient(self, y_true, y_pred):
        return self.mse.gradient(y_true, y_pred)


def reference_fit(network, loss, optimizer, X, y, epochs, batch_size, generator):
    """The training loop written out by hand: one permutation per epoch,
    consecutive batches, losses weighted by batch size."""
    losses = []
    for _ in range(epochs):
        order = generator.permutation(len(X))
        values, sizes = [], []
        for start in range(0, len(X), batch_size):
            index = order[start:start + batch_size]
            outputs = network.forward(X[index], training=True)
            values.append(loss.value(y[index], outputs))
            sizes.append(len(index))
            network.backward(loss.gradient(y[index], outputs))
            optimizer.step()
        losses.append(float(np.average(values, weights=sizes)))
    return losses


# =============================================================================
# 1. predict
# =============================================================================
@pytest.mark.parametrize("batch_size", [1, 7, 50, 299, 300, 301, 10_000])
def test_predict_equals_one_forward_pass_for_every_batch_size(batch_size):
    network = classifier()
    X, _ = blobs()
    expected = network.forward(X)
    result = predict(network, X, batch_size)
    assert result.shape == (300, 3)
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-15)


def test_predict_keeps_the_order_of_the_rows():
    network = classifier()
    X, _ = blobs(50)
    np.testing.assert_allclose(predict(network, X[::-1], 8), predict(network, X, 8)[::-1], rtol=1e-14,
                               atol=1e-15)


def test_predict_runs_in_inference_mode_in_consecutive_batches():
    spy = Spy()
    X = np.arange(23.0).reshape(-1, 1)
    np.testing.assert_array_equal(predict(Network([spy]), X, 10), X)
    assert spy.calls == [(False, 10), (False, 10), (False, 3)]


def test_predict_accepts_lists_and_a_single_row():
    spy = Spy()
    np.testing.assert_array_equal(predict(Network([spy]), [[1.0, 2.0]]), [[1.0, 2.0]])


def test_predict_returns_a_new_array():
    X = np.ones((4, 2))
    result = predict(Network([Spy()]), X, 100)
    assert not np.shares_memory(result, X)


@pytest.mark.parametrize("X", [np.empty((0, 2)), 1.0], ids=["no_rows", "scalar"])
def test_predict_needs_a_sample(X):
    with pytest.raises(ValueError, match="predict needs at least one sample"):
        predict(classifier(), X)


@pytest.mark.parametrize("batch_size, error, message", [
    (0, ValueError, "batch_size must be positive"),
    (-3, ValueError, "batch_size must be positive"),
    (2.0, TypeError, "batch_size must be an integer"),
    ("8", TypeError, "batch_size must be an integer"),
])
def test_predict_validates_the_batch_size(batch_size, error, message):
    with pytest.raises(error, match=message):
        predict(classifier(), np.ones((3, 2)), batch_size)


# =============================================================================
# 2. evaluate
# =============================================================================
def test_evaluate_reports_the_loss_of_all_outputs():
    network = classifier()
    X, y = blobs()
    loss = SparseCategoricalCrossentropy()
    result = evaluate(network, loss, X, y, batch_size=64)
    assert list(result) == ["loss"]
    assert result["loss"] == pytest.approx(loss.value(y, network.forward(X)), rel=1e-13)


def test_evaluate_loss_equals_the_batch_losses_weighted_by_batch_size():
    network = classifier()
    X, y = blobs(103)
    loss = SparseCategoricalCrossentropy()
    sizes = [40, 40, 23]
    batch_losses = [loss.value(y[i:i + 40], network.forward(X[i:i + 40])) for i in (0, 40, 80)]
    assert evaluate(network, loss, X, y, batch_size=40)["loss"] == pytest.approx(
        np.average(batch_losses, weights=sizes), rel=1e-13)


def test_evaluate_computes_every_metric_in_order():
    network = classifier()
    X, y = blobs()
    outputs = network.forward(X)
    result = evaluate(network, SparseCategoricalCrossentropy(), X, y,
                      metrics={"accuracy": accuracy, "errors": lambda t, p: 1 - accuracy(t, p)})
    assert list(result) == ["loss", "accuracy", "errors"]
    assert result["accuracy"] == accuracy(y, outputs)
    assert result["errors"] == pytest.approx(1 - accuracy(y, outputs))


def test_evaluate_passes_the_raw_outputs_to_the_metrics():
    network = classifier()
    X, y = blobs(30)
    seen = {}

    def record(y_true, y_pred):
        seen["shape"] = y_pred.shape
        return 0.0

    evaluate(network, SparseCategoricalCrossentropy(), X, y, metrics={"record": record})
    assert seen["shape"] == (30, 3)


def test_evaluate_changes_nothing_in_the_network():
    network = classifier()
    before = weights(network)
    X, y = blobs()
    evaluate(network, SparseCategoricalCrossentropy(), X, y, metrics={"accuracy": accuracy})
    for value, parameter in zip(before, network.parameters):
        np.testing.assert_array_equal(parameter.value, value)
        assert parameter.grad is None


def test_evaluate_lets_the_loss_check_the_targets():
    with pytest.raises(ValueError):
        evaluate(classifier(), SparseCategoricalCrossentropy(), np.ones((3, 2)), [0, 1])


# =============================================================================
# 3. fit against a reference loop
# =============================================================================
@pytest.mark.parametrize("batch_size", [1, 8, 10, 37, 100])
def test_fit_matches_the_hand_written_loop(batch_size):
    """Same permutations, same batches, same updates; 37 rows give a small last batch."""
    X, y = regression_data()
    network, reference = regressor(), regressor()
    history = fit(network, MSE(), SGD(network.parameters, 0.05), X, y,
                  epochs=4, batch_size=batch_size, random_generator=rng(5))
    expected = reference_fit(reference, MSE(), SGD(reference.parameters, 0.05), X, y, 4, batch_size, rng(5))
    assert_same_weights(network, reference)
    assert history["loss"] == pytest.approx(expected, rel=1e-13)


def test_epoch_loss_weights_the_last_smaller_batch_by_its_size():
    """5 rows in batches of 4 and 1: the plain mean would count the single row as much as four."""
    spy_loss = LossFailingAt(call=10**9)
    values = []
    original = spy_loss.value

    def recording_value(y_true, y_pred):
        values.append((original(y_true, y_pred), len(y_true)))
        return values[-1][0]

    spy_loss.value = recording_value
    X, y = regression_data(5)
    network = regressor()
    history = fit(network, spy_loss, SGD(network.parameters, 0.01), X, y, epochs=1, batch_size=4,
                  random_generator=rng())
    (first, n_first), (second, n_second) = values
    assert (n_first, n_second) == (4, 1)
    assert history["loss"][0] == pytest.approx((4 * first + second) / 5, rel=1e-15)
    assert history["loss"][0] != pytest.approx((first + second) / 2, rel=1e-6)


def test_fit_takes_one_step_per_batch():
    X, y = regression_data(37)
    network = regressor()
    optimizer = CountingSGD(network.parameters, 0.01)
    fit(network, MSE(), optimizer, X, y, epochs=3, batch_size=10, random_generator=rng())
    assert optimizer.steps == 3 * 4


def test_fit_trains_in_training_mode_and_validates_in_inference_mode():
    spy = Spy()
    network = Network([spy, Dense(1, 1, random_generator=rng())])
    X = np.arange(12.0).reshape(-1, 1)
    fit(network, MSE(), SGD(network.parameters, 1e-4), X, X, epochs=2, batch_size=5, random_generator=rng(),
        validation_data=(X[:3], X[:3]))
    epoch = [(True, 5), (True, 5), (True, 2), (False, 3)]
    assert spy.calls == epoch + epoch


def test_fit_uses_the_generator_for_the_order_of_the_batches():
    X, y = regression_data()
    first, second, third = regressor(), regressor(), regressor()
    for network, seed in ((first, 3), (second, 3), (third, 4)):
        fit(network, MSE(), SGD(network.parameters, 0.05), X, y, epochs=2, batch_size=8,
            random_generator=rng(seed))
    assert_same_weights(first, second)
    assert not np.array_equal(first.parameters[0].value, third.parameters[0].value)


def test_fit_leaves_no_gradient_behind():
    X, y = regression_data()
    network = regressor()
    fit(network, MSE(), SGD(network.parameters, 0.05), X, y, epochs=1, random_generator=rng())
    assert all(parameter.grad is None for parameter in network.parameters)


# =============================================================================
# 4. History, validation, learning
# =============================================================================
def test_history_without_validation_has_only_the_training_loss():
    X, y = regression_data()
    network = regressor()
    history = fit(network, MSE(), SGD(network.parameters, 0.05), X, y, epochs=5, random_generator=rng())
    assert list(history) == ["loss"]
    assert len(history["loss"]) == 5
    assert all(type(value) is float for value in history["loss"])


def test_history_with_validation_and_metrics():
    X, y = blobs()
    network = classifier()
    history = fit(network, SparseCategoricalCrossentropy(), SGD(network.parameters, 0.1), X[:200], y[:200],
                  epochs=3, random_generator=rng(), validation_data=(X[200:], y[200:]),
                  metrics={"accuracy": accuracy, "worst": lambda t, p: 0.5})
    assert list(history) == ["loss", "val_loss", "val_accuracy", "val_worst"]
    assert all(len(values) == 3 for values in history.values())
    assert history["val_worst"] == [0.5, 0.5, 0.5]


def test_validation_values_are_those_of_the_weights_after_the_epoch():
    X, y = blobs()
    network = classifier()
    loss = SparseCategoricalCrossentropy()
    history = fit(network, loss, SGD(network.parameters, 0.1), X[:200], y[:200], epochs=2, random_generator=rng(),
                  validation_data=(X[200:], y[200:]), metrics={"accuracy": accuracy})
    final = evaluate(network, loss, X[200:], y[200:], metrics={"accuracy": accuracy})
    assert history["val_loss"][-1] == final["loss"]
    assert history["val_accuracy"][-1] == final["accuracy"]


def test_validation_data_may_be_a_list():
    X, y = regression_data()
    network = regressor()
    history = fit(network, MSE(), SGD(network.parameters, 0.05), X, y, epochs=1, random_generator=rng(),
                  validation_data=[X[:5], y[:5]])
    assert len(history["val_loss"]) == 1


def test_a_classifier_learns_three_blobs():
    X, y = blobs(600)
    X_train, X_test, y_train, y_test = train_test_split(X, y, 0.25, random_generator=rng(7))
    network = classifier(hidden=16)
    history = fit(network, SparseCategoricalCrossentropy(), SGD(network.parameters, 0.1), X_train, y_train,
                  epochs=10, batch_size=32, random_generator=rng(8), validation_data=(X_test, y_test),
                  metrics={"accuracy": accuracy})
    assert history["loss"][-1] < history["loss"][0] / 5
    assert history["val_accuracy"][-1] > 0.95
    matrix = confusion_matrix(y_test, predict(network, X_test), 3)
    assert np.trace(matrix) / matrix.sum() == history["val_accuracy"][-1]


def test_a_regression_network_reduces_the_loss_every_few_epochs():
    X, y = regression_data(200)
    network = regressor()
    history = fit(network, MSE(), SGD(network.parameters, 0.05), X, y, epochs=30, batch_size=16,
                  random_generator=rng())
    assert history["loss"][-1] < history["loss"][0] / 3
    assert all(later < earlier for earlier, later in zip(history["loss"][::10], history["loss"][9::10]))


def test_fit_with_one_sample_and_a_batch_larger_than_the_data():
    network = regressor()
    history = fit(network, MSE(), SGD(network.parameters, 0.05), np.ones((1, 3)), np.zeros((1, 2)),
                  epochs=2, batch_size=64, random_generator=rng())
    assert len(history["loss"]) == 2


# =============================================================================
# 5. Divergence
# =============================================================================
def test_a_too_large_learning_rate_raises_a_clear_error_without_warnings():
    """Tests run with warnings as errors: an overflow warning would fail first."""
    X, y = regression_data(100)
    network = Network([Dense(3, 2, random_generator=rng())])
    with pytest.raises(RuntimeError, match="training diverged in epoch \\d+: the batch loss is (inf|nan); "
                                           "try a smaller learning rate"):
        fit(network, MSE(), SGD(network.parameters, 50.0), X, 1000 * y, epochs=200, random_generator=rng())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_divergence_is_detected_in_the_batch_where_it_happens(bad):
    """The 6th batch (epoch 2, batch 2) has a bad loss: no step is taken for it or later."""
    X, y = regression_data(40)
    network = regressor()
    optimizer = CountingSGD(network.parameters, 0.01)
    with pytest.raises(RuntimeError, match="diverged in epoch 2") as info:
        fit(network, LossFailingAt(call=6, bad=bad), optimizer, X, y, epochs=5, batch_size=10,
            random_generator=rng())
    assert optimizer.steps == 5
    assert "losses of the epochs before: [" in str(info.value)


def test_divergence_message_contains_the_earlier_epoch_losses():
    X, y = regression_data(20)
    network = regressor()
    with pytest.raises(RuntimeError) as info:
        fit(network, LossFailingAt(call=3), SGD(network.parameters, 0.01), X, y, epochs=3, batch_size=10,
            random_generator=rng())
    message = str(info.value)
    assert "epoch 2" in message and message.count(",") == 0 and "[" in message and "[]" not in message


# =============================================================================
# 6. verbose and the progress line
# =============================================================================
def test_verbose_prints_one_line_per_epoch(capsys):
    X, y = blobs(60)
    network = classifier()
    fit(network, SparseCategoricalCrossentropy(), SGD(network.parameters, 0.1), X[:40], y[:40], epochs=3,
        random_generator=rng(), validation_data=(X[40:], y[40:]), metrics={"accuracy": accuracy}, verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("epoch 1/3  loss ")
    assert " val_loss " in lines[2] and " val_accuracy " in lines[2]


def test_silent_by_default(capsys):
    X, y = regression_data()
    network = regressor()
    fit(network, MSE(), SGD(network.parameters, 0.05), X, y, epochs=2, random_generator=rng())
    assert capsys.readouterr().out == ""


def test_progress_line_format_and_alignment():
    history = {"loss": [0.5, 0.28414], "val_accuracy": [0.8, 0.91234]}
    assert _format_epoch(3, 10, history) == "epoch  3/10  loss 0.2841  val_accuracy 0.9123"
    assert _format_epoch(10, 10, history) == "epoch 10/10  loss 0.2841  val_accuracy 0.9123"
    assert _format_epoch(1, 1, history) == "epoch 1/1  loss 0.2841  val_accuracy 0.9123"


# =============================================================================
# 7. Validation before the first step
# =============================================================================
def fit_call(**overrides):
    X, y = regression_data(12)
    network = regressor()
    arguments = dict(epochs=2, batch_size=4, random_generator=rng())
    arguments.update(overrides)
    x_arg, y_arg = arguments.pop("X", X), arguments.pop("y", y)
    return network, lambda: fit(network, MSE(), SGD(network.parameters, 0.05), x_arg, y_arg, **arguments)


@pytest.mark.parametrize("overrides, error, message", [
    ({"epochs": 0}, ValueError, "epochs must be positive"),
    ({"epochs": 2.0}, TypeError, "epochs must be an integer"),
    ({"batch_size": 0}, ValueError, "batch_size must be positive"),
    ({"batch_size": "8"}, TypeError, "batch_size must be an integer"),
    ({"random_generator": None}, TypeError, "random_generator must be a np.random.Generator"),
    ({"random_generator": 0}, TypeError, "random_generator must be a np.random.Generator"),
    ({"random_generator": np.random.RandomState(0)}, TypeError, "random_generator must be"),
    ({"verbose": 1}, TypeError, "verbose must be a bool, got int"),
    ({"verbose": "yes"}, TypeError, "verbose must be a bool"),
    ({"X": np.ones((11, 3))}, ValueError, "X has 11 rows but y has 12"),
    ({"X": np.empty((0, 3)), "y": np.empty((0, 2))}, ValueError, "fit needs at least one training sample"),
    ({"X": 1.0}, ValueError, "at least one dimension"),
    ({"X": [["a", "b", "c"]] * 12}, TypeError, "expected real numbers for X"),
    ({"y": None}, ValueError, "y is required unless X is a DataLoader"),
    ({"validation_data": np.ones((3, 3))}, TypeError, "validation_data must be a pair"),
    ({"validation_data": (np.ones((3, 3)),)}, TypeError, "validation_data must be a pair"),
    ({"validation_data": (np.ones((3, 3)), np.ones((3, 2)), None)}, TypeError, "must be a pair"),
    ({"validation_data": (np.ones((3, 3)), np.ones((2, 2)))}, ValueError, "X has 3 rows but y has 2"),
    ({"validation_data": (np.empty((0, 3)), np.empty((0, 2)))}, ValueError, "validation_data needs at least one"),
    ({"metrics": {"accuracy": accuracy}}, ValueError, "metrics are computed on validation_data"),
    ({"metrics": [accuracy]}, TypeError, "metrics must be a dict of name -> function"),
], ids=["epochs_zero", "epochs_float", "batch_zero", "batch_str", "generator_none", "generator_int",
        "random_state", "verbose_int", "verbose_str", "lengths", "empty", "scalar", "strings", "no_y", "val_array",
        "val_single", "val_triple", "val_lengths", "val_empty", "metrics_without_val", "metrics_list"])
def test_invalid_arguments_raise_before_the_first_step(overrides, error, message):
    network, call = fit_call(**overrides)
    before = weights(network)
    with pytest.raises(error, match=message):
        call()
    for value, parameter in zip(before, network.parameters):
        np.testing.assert_array_equal(parameter.value, value)


def test_a_failed_call_draws_nothing_from_the_generator():
    generator = rng(11)
    _, call = fit_call(random_generator=generator, verbose="no")
    with pytest.raises(TypeError):
        call()
    assert generator.integers(10**9) == rng(11).integers(10**9)


@pytest.mark.parametrize("metrics, error, message", [
    ({"loss": accuracy}, ValueError, "'loss' is reserved"),
    ({1: accuracy}, TypeError, "metric names must be str, got int"),
    ({"accuracy": 0.9}, TypeError, "metric 'accuracy' must be a function, got float"),
    ((("accuracy", accuracy),), TypeError, "got tuple"),
])
def test_invalid_metrics(metrics, error, message):
    X, y = blobs(10)
    with pytest.raises(error, match=message):
        evaluate(classifier(), SparseCategoricalCrossentropy(), X, y, metrics=metrics)


def test_check_metrics_returns_a_new_dict():
    metrics = {"accuracy": accuracy}
    checked = _check_metrics(metrics)
    assert checked == metrics and checked is not metrics
    assert _check_metrics(None) == {}


# =============================================================================
# 8. No modification of the arguments
# =============================================================================
def test_fit_evaluate_and_predict_do_not_modify_the_data():
    X, y = regression_data()
    X_val, y_val = regression_data(8, seed=9)
    arrays = (X, y, X_val, y_val)
    copies = [array.copy() for array in arrays]
    for array in arrays:
        array.flags.writeable = False
    network = regressor()
    fit(network, MSE(), SGD(network.parameters, 0.05), X, y, epochs=2, random_generator=rng(),
        validation_data=(X_val, y_val))
    evaluate(network, MSE(), X_val, y_val)
    predict(network, X)
    for array, copy in zip(arrays, copies):
        np.testing.assert_array_equal(array, copy)


# =============================================================================
# 9. DataLoader
# =============================================================================
def pixels(n_samples=37):
    g = rng(12)
    return g.integers(0, 256, size=(n_samples, 3), dtype=np.uint8), g.normal(size=(n_samples, 2))


def scale(X_batch):
    return X_batch / 255


@pytest.mark.parametrize("batch_size", [None, 5])
def test_fit_with_loaders_equals_fit_with_arrays_bit_for_bit(batch_size):
    X, y = pixels()
    size = {} if batch_size is None else {"batch_size": batch_size}          # both defaults are 32
    first, second = regressor(), regressor()
    with_arrays = fit(first, MSE(), SGD(first.parameters, 0.1), X / 255, y, epochs=3, random_generator=rng(4),
                      validation_data=(X[:9] / 255, y[:9]), metrics={"m": MSE().value}, **size)
    with_loaders = fit(second, MSE(), SGD(second.parameters, 0.1),
                       DataLoader(X, y, random_generator=rng(4), transform=scale, **size), epochs=3,
                       validation_data=DataLoader(X[:9], y[:9], 9, transform=scale), metrics={"m": MSE().value})
    assert with_arrays == with_loaders
    assert_same_weights(first, second)


@pytest.mark.parametrize("batch_size", [1, 10, 100])
def test_predict_and_evaluate_with_a_loader(batch_size):
    X, y = pixels()
    network = regressor()
    loader = DataLoader(X, y, batch_size, transform=scale)
    np.testing.assert_array_equal(predict(network, loader), predict(network, X / 255, batch_size))
    metrics = {"first": lambda t, p: float(np.sum(t[0] - p[0]))}
    assert (evaluate(network, MSE(), loader, metrics=metrics)
            == evaluate(network, MSE(), X / 255, y, metrics=metrics, batch_size=batch_size))


def test_loader_arguments_that_make_no_sense_are_rejected():
    X, y = pixels(8)
    network = regressor()
    before = weights(network)
    loader = DataLoader(X, y, 4)

    def run(X=loader, y=None, **kwargs):
        return fit(network, MSE(), SGD(network.parameters, 0.1), X, y, epochs=1, **kwargs)

    for kwargs, message in [
        ({"y": y}, "already contains the targets"),
        ({"batch_size": 4}, "its own batch_size"),
        ({"random_generator": rng()}, "its own random_generator"),
        ({"X": DataLoader(X, y, 9, drop_last=True)}, "no batches"),
        ({"validation_data": DataLoader(X, y, random_generator=rng())}, "every row in its order"),
        ({"validation_data": DataLoader(X, y, drop_last=True)}, "every row in its order"),
    ]:
        with pytest.raises(ValueError, match=message):
            run(**kwargs)
    with pytest.raises(ValueError, match="its own batch_size"):
        predict(network, loader, 4)
    with pytest.raises(ValueError, match="already contains the targets"):
        evaluate(network, MSE(), loader, y)
    with pytest.raises(ValueError, match="y is required"):
        evaluate(network, MSE(), X)
    for bad in [DataLoader(X, y, random_generator=rng()), DataLoader(X, y, 4, drop_last=True)]:
        with pytest.raises(ValueError, match="every row in its order"):
            predict(network, bad)
        with pytest.raises(ValueError, match="every row in its order"):
            evaluate(network, MSE(), bad)
    for value, parameter in zip(before, network.parameters):
        np.testing.assert_array_equal(parameter.value, value)


@pytest.mark.parametrize("as_loader", [False, True])
def test_predict_keeps_no_arrays_in_the_network(as_loader):
    network = Network([Dense(50, 50, random_generator=rng()), ReLU()] * 1 + [Dense(50, 1, random_generator=rng())])
    X = np.ones((5000, 50))
    data = DataLoader(X, np.zeros(5000), 5000) if as_loader else X
    tracemalloc.start()
    try:
        output = predict(network, data, None if as_loader else 5000)
        kept = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert kept < 2 * output.nbytes + 50_000           # one cached hidden layer alone would be 2 MB
