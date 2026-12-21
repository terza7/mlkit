"""Tests of src/mlkit/data.py (one_hot, train_test_split, iterate_minibatches, DataLoader).

Sections:
    1. one_hot.
    2. train_test_split: sizes, pairing, randomness, validation.
    3. iterate_minibatches: coverage, batch sizes, shuffling, validation.
    4. Arguments are never modified, outputs never share memory.
    5. Link to training: batch gradients add up to the full gradient.
    6. DataLoader: batches, passes and shuffling, the same batches as
       iterate_minibatches, per-batch conversion and memory, transform,
       references instead of copies, validation.
"""

import math
import tracemalloc

import numpy as np
import pytest

from mlkit.data import DataLoader, iterate_minibatches, one_hot, train_test_split
from mlkit.losses import MSE, CategoricalCrossentropy, SparseCategoricalCrossentropy
from mlkit.neural_network.activations import Softmax, Tanh
from mlkit.neural_network.initializers import RandomNormal
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network


def rng(seed=0):
    return np.random.default_rng(seed)


def paired_data(n_samples, n_features=3):
    """X with row index n in column 0, and y = that index: pairing is checkable."""
    X = np.zeros((n_samples, n_features))
    X[:, 0] = np.arange(n_samples)
    X[:, 1:] = rng(99).normal(size=(n_samples, n_features - 1))
    return X, np.arange(n_samples)


def assert_paired(X_part, y_part):
    np.testing.assert_array_equal(X_part[:, 0], y_part)


# =============================================================================
# 1. one_hot
# =============================================================================
def test_one_hot_hand_example():
    np.testing.assert_array_equal(one_hot([2, 0, 1, 2], 3), [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


@pytest.mark.parametrize("n_classes", [1, 2, 10])
def test_one_hot_rows_have_a_single_one_in_the_label_column(n_classes):
    labels = rng(n_classes).integers(0, n_classes, size=50)
    encoded = one_hot(labels, n_classes)
    assert encoded.shape == (50, n_classes) and encoded.dtype == np.float64
    np.testing.assert_array_equal(encoded.sum(axis=1), np.ones(50))
    np.testing.assert_array_equal(encoded.argmax(axis=1), labels)
    assert set(np.unique(encoded)) <= {0.0, 1.0}


def test_one_hot_classes_that_never_occur_give_zero_columns():
    np.testing.assert_array_equal(one_hot([0, 0], 4)[:, 1:], np.zeros((2, 3)))


def test_one_hot_of_an_empty_array():
    assert one_hot(np.array([], dtype=int), 5).shape == (0, 5)


def test_one_hot_accepts_whole_floats_and_numpy_ints():
    np.testing.assert_array_equal(one_hot(np.array([1.0, 0.0]), np.int64(2)), [[0, 1], [1, 0]])


def test_one_hot_matches_sparse_crossentropy():
    """CCE with one_hot(labels) equals sparse CCE with the labels."""
    labels = rng(1).integers(0, 4, size=12)
    probabilities = rng(2).dirichlet(np.ones(4), size=12)
    assert CategoricalCrossentropy().value(one_hot(labels, 4), probabilities) == pytest.approx(
        SparseCategoricalCrossentropy().value(labels, probabilities), rel=1e-14)


@pytest.mark.parametrize("labels, n_classes, error, message", [
    ([0, 3], 3, ValueError, "labels must be in \\[0, 3\\)"),
    ([-1], 3, ValueError, "labels must be in"),
    ([0.5], 3, ValueError, "whole numbers"),
    ([True, False], 2, TypeError, "labels must be integers"),
    ([[0, 1]], 2, ValueError, "labels must have shape \\(N,\\)"),
    ([0], 0, ValueError, "n_classes must be positive"),
    ([0], 2.0, TypeError, "n_classes must be an integer"),
], ids=["too_large", "negative", "fraction", "bool", "2d", "zero_classes", "float_classes"])
def test_one_hot_rejects_invalid_input(labels, n_classes, error, message):
    with pytest.raises(error, match=message):
        one_hot(labels, n_classes)


# =============================================================================
# 2. train_test_split
# =============================================================================
@pytest.mark.parametrize("n_samples, fraction, n_test", [
    (10, 0.2, 2), (10, 0.25, 3), (10, 0.5, 5), (10, 0.01, 1), (10, 0.9, 9), (3, 0.5, 2), (2, 0.5, 1),
    (25, 0.28, 7), (10, 0.7, 7), (10, 0.3, 3), (60000, 0.1, 6000), (100, 1 / 3, 34),
])
def test_split_sizes_are_ceil_of_fraction_times_n(n_samples, fraction, n_test):
    X, y = paired_data(n_samples)
    X_train, X_test, y_train, y_test = train_test_split(X, y, fraction, random_generator=rng())
    assert (len(X_test), len(y_test)) == (n_test, n_test)
    assert (len(X_train), len(y_train)) == (n_samples - n_test, n_samples - n_test)


def test_split_float_products_just_above_a_whole_number_are_not_rounded_up():
    """0.28 * 25 == 7.000000000000001 in floating point; the test set must have 7 rows, not 8."""
    assert 0.28 * 25 > 7
    for n_samples in range(2, 120):
        for k in range(1, n_samples):
            fraction = k / n_samples
            _, X_test, _, _ = train_test_split(np.zeros((n_samples, 1)), np.zeros(n_samples), fraction,
                                               random_generator=rng())
            assert len(X_test) == k, (k, n_samples)


def test_split_default_fraction_is_one_fifth():
    _, X_test, _, _ = train_test_split(*paired_data(10), random_generator=rng())
    assert len(X_test) == 2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_is_a_partition_and_keeps_rows_paired(seed):
    X, y = paired_data(37)
    X_train, X_test, y_train, y_test = train_test_split(X, y, 0.3, random_generator=rng(seed))
    assert_paired(X_train, y_train)
    assert_paired(X_test, y_test)
    np.testing.assert_array_equal(np.sort(np.concatenate([y_train, y_test])), np.arange(37))
    assert not set(y_train) & set(y_test)
    for part, labels in ((X_train, y_train), (X_test, y_test)):
        np.testing.assert_array_equal(part, X[labels])     # whole rows, unchanged


def test_split_shuffles_with_the_generator_and_is_reproducible():
    X, y = paired_data(50)
    first = train_test_split(X, y, 0.2, random_generator=rng(5))
    again = train_test_split(X, y, 0.2, random_generator=rng(5))
    other = train_test_split(X, y, 0.2, random_generator=rng(6))
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[3], other[3])
    assert not np.array_equal(first[2], np.arange(40))     # not just the first 40 rows in order


def test_split_uses_exactly_one_permutation_of_the_generator():
    X, y = paired_data(20)
    _, _, y_train, y_test = train_test_split(X, y, 0.25, random_generator=rng(8))
    order = rng(8).permutation(20)
    np.testing.assert_array_equal(y_test, order[:5])
    np.testing.assert_array_equal(y_train, order[5:])


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float32, np.float64])
def test_split_keeps_the_dtypes_of_X_and_y(dtype):
    X = np.arange(12, dtype=dtype).reshape(6, 2)
    y = np.array([0, 1, 2, 0, 1, 2], dtype=np.int8)
    X_train, X_test, y_train, y_test = train_test_split(X, y, 0.5, random_generator=rng())
    assert X_train.dtype == X_test.dtype == dtype
    assert y_train.dtype == y_test.dtype == np.int8


def test_split_works_for_multidimensional_inputs_and_one_hot_targets():
    X = rng(1).normal(size=(10, 28, 28))
    y = one_hot(rng(2).integers(0, 10, size=10), 10)
    X_train, X_test, y_train, y_test = train_test_split(X, y, 0.3, random_generator=rng())
    assert X_train.shape == (7, 28, 28) and X_test.shape == (3, 28, 28)
    assert y_train.shape == (7, 10) and y_test.shape == (3, 10)


def test_split_global_random_state_is_not_touched():
    np.random.seed(3)
    before = np.random.get_state()[1].copy(), np.random.get_state()[2]
    train_test_split(*paired_data(10), random_generator=rng())
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], before[0])
    assert after[2] == before[1]


@pytest.mark.parametrize("fraction, error, message", [
    (0, ValueError, "strictly between 0 and 1"), (1, ValueError, "strictly between 0 and 1"),
    (-0.2, ValueError, "strictly between"), (1.5, ValueError, "strictly between"),
    (float("nan"), ValueError, "test_fraction must be finite"),
    (float("inf"), ValueError, "test_fraction must be finite"),
    (True, TypeError, "test_fraction must be a real number"),
    ("0.2", TypeError, "test_fraction must be a real number"),
])
def test_split_rejects_invalid_fractions(fraction, error, message):
    with pytest.raises(error, match=message):
        train_test_split(*paired_data(10), fraction, random_generator=rng())


@pytest.mark.parametrize("n_samples, fraction", [(1, 0.5), (1, 0.01), (10, 0.95), (10, 0.999), (0, 0.5)])
def test_split_rejects_an_empty_training_set(n_samples, fraction):
    with pytest.raises(ValueError, match="leaves an empty training set"):
        train_test_split(np.zeros((n_samples, 2)), np.zeros(n_samples), fraction, random_generator=rng())


@pytest.mark.parametrize("bad", [None, 0, np.random.RandomState(0), np.random.PCG64(0)],
                         ids=["None", "int", "RandomState", "bit_generator"])
def test_split_requires_a_generator(bad):
    with pytest.raises(TypeError, match="random_generator must be a np.random.Generator"):
        train_test_split(*paired_data(10), random_generator=bad)


def test_split_generator_is_required_and_keyword_only():
    with pytest.raises(TypeError):
        train_test_split(*paired_data(10))
    with pytest.raises(TypeError):
        train_test_split(*paired_data(10), 0.2, rng())


def test_split_rejects_mismatched_and_scalar_inputs():
    with pytest.raises(ValueError, match="X has 10 rows but y has 9"):
        train_test_split(np.zeros((10, 2)), np.zeros(9), random_generator=rng())
    with pytest.raises(ValueError, match="at least one dimension"):
        train_test_split(5.0, [1], random_generator=rng())
    with pytest.raises(ValueError, match="at least one dimension"):
        train_test_split([1.0], 1, random_generator=rng())
    with pytest.raises(TypeError, match="expected real numbers for X"):
        train_test_split([["a"], ["b"]], [0, 1], random_generator=rng())


# =============================================================================
# 3. iterate_minibatches
# =============================================================================
def batch_sizes(n_samples, batch_size, **kwargs):
    return [len(y) for _, y in iterate_minibatches(*paired_data(n_samples), batch_size, **kwargs)]


@pytest.mark.parametrize("n_samples, batch_size, sizes, sizes_drop_last", [
    (10, 3, [3, 3, 3, 1], [3, 3, 3]), (10, 5, [5, 5], [5, 5]), (10, 10, [10], [10]),
    (10, 11, [10], []), (10, 1, [1] * 10, [1] * 10), (1, 4, [1], []), (0, 3, [], []),
])
def test_batch_sizes(n_samples, batch_size, sizes, sizes_drop_last):
    assert batch_sizes(n_samples, batch_size) == sizes
    assert batch_sizes(n_samples, batch_size, drop_last=True) == sizes_drop_last
    assert batch_sizes(n_samples, batch_size, random_generator=rng()) == sizes
    assert len(sizes) == math.ceil(n_samples / batch_size)
    assert len(sizes_drop_last) == n_samples // batch_size


def test_without_a_generator_the_order_is_kept():
    labels = np.concatenate([y for _, y in iterate_minibatches(*paired_data(11), 4)])
    np.testing.assert_array_equal(labels, np.arange(11))


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("batch_size", [1, 3, 7, 50])
def test_every_row_appears_exactly_once_per_epoch_and_stays_paired(seed, batch_size):
    X, y = paired_data(23)
    seen = []
    for X_batch, y_batch in iterate_minibatches(X, y, batch_size, random_generator=rng(seed)):
        assert_paired(X_batch, y_batch)
        np.testing.assert_array_equal(X_batch, X[y_batch])
        seen.extend(y_batch.tolist())
    assert sorted(seen) == list(range(23))


def test_drop_last_drops_only_the_incomplete_batch():
    seen = [y for _, y in iterate_minibatches(*paired_data(10), 3, drop_last=True)]
    np.testing.assert_array_equal(np.concatenate(seen), np.arange(9))


def test_the_order_is_one_permutation_of_the_generator():
    labels = np.concatenate([y for _, y in iterate_minibatches(*paired_data(17), 5, random_generator=rng(4))])
    np.testing.assert_array_equal(labels, rng(4).permutation(17))


def test_each_call_is_a_new_epoch_with_a_new_order():
    generator = rng(3)
    X, y = paired_data(30)
    epochs = [np.concatenate([b for _, b in iterate_minibatches(X, y, 7, random_generator=generator)])
              for _ in range(3)]
    assert not np.array_equal(epochs[0], epochs[1]) and not np.array_equal(epochs[1], epochs[2])
    for epoch in epochs:
        np.testing.assert_array_equal(np.sort(epoch), np.arange(30))


def test_same_seed_gives_the_same_batches():
    X, y = paired_data(20)
    first = list(iterate_minibatches(X, y, 6, random_generator=rng(9)))
    second = list(iterate_minibatches(X, y, 6, random_generator=rng(9)))
    for (Xa, ya), (Xb, yb) in zip(first, second, strict=True):
        np.testing.assert_array_equal(Xa, Xb)
        np.testing.assert_array_equal(ya, yb)


def test_the_order_is_drawn_when_the_function_is_called():
    """Two iterators created in a row get the first and the second permutation of the generator."""
    X, y = paired_data(12)
    generator = rng(10)
    first = iterate_minibatches(X, y, 12, random_generator=generator)
    second = iterate_minibatches(X, y, 12, random_generator=generator)
    reference = rng(10)
    expected_first, expected_second = reference.permutation(12), reference.permutation(12)
    np.testing.assert_array_equal(next(second)[1], expected_second)    # consumed in reverse order
    np.testing.assert_array_equal(next(first)[1], expected_first)


def test_the_result_is_a_one_shot_iterator():
    iterator = iterate_minibatches(*paired_data(6), 4)
    assert iter(iterator) is iterator
    assert len(list(iterator)) == 2 and list(iterator) == []


def test_global_random_state_is_not_touched():
    np.random.seed(4)
    before = np.random.get_state()[1].copy()
    list(iterate_minibatches(*paired_data(10), 3, random_generator=rng()))
    np.testing.assert_array_equal(np.random.get_state()[1], before)


def test_dtypes_and_shapes_of_the_batches():
    X = np.arange(30, dtype=np.int16).reshape(5, 3, 2)
    y = np.arange(5, dtype=np.uint8)
    for X_batch, y_batch in iterate_minibatches(X, y, 2):
        assert X_batch.dtype == np.float64 and X_batch.shape[1:] == (3, 2)
        assert y_batch.dtype == np.uint8


def test_numpy_bool_and_int_arguments_are_accepted():
    assert batch_sizes(10, np.int64(4), drop_last=np.True_) == [4, 4]


# The arguments must be checked when iterate_minibatches is called, before any next():
# each case calls the function without iterating.
@pytest.mark.parametrize("kwargs, error, message", [
    ({"batch_size": 0}, ValueError, "batch_size must be positive"),
    ({"batch_size": -3}, ValueError, "batch_size must be positive"),
    ({"batch_size": 2.0}, TypeError, "batch_size must be an integer"),
    ({"batch_size": True}, TypeError, "batch_size must be an integer"),
    ({"batch_size": 2, "random_generator": 0}, TypeError, "random_generator must be a np.random.Generator"),
    ({"batch_size": 2, "random_generator": np.random.RandomState(0)}, TypeError, "np.random.Generator"),
    ({"batch_size": 2, "drop_last": 1}, TypeError, "drop_last must be a bool, got int"),
    ({"batch_size": 2, "drop_last": None}, TypeError, "drop_last must be a bool, got NoneType"),
    ({"batch_size": 2, "drop_last": "yes"}, TypeError, "drop_last must be a bool"),
], ids=["zero", "negative", "float", "bool", "int_seed", "RandomState", "drop_last_int", "drop_last_None",
        "drop_last_str"])
def test_invalid_arguments_raise_immediately_without_iterating(kwargs, error, message):
    batch_size = kwargs.pop("batch_size")
    with pytest.raises(error, match=message):
        iterate_minibatches(*paired_data(10), batch_size, **kwargs)


def test_invalid_data_raises_immediately():
    with pytest.raises(ValueError, match="X has 4 rows but y has 3"):
        iterate_minibatches(np.zeros((4, 2)), np.zeros(3), 2)
    with pytest.raises(ValueError, match="at least one dimension"):
        iterate_minibatches(np.float64(1.0), np.float64(1.0), 1)
    with pytest.raises(TypeError, match="expected real numbers for X"):
        iterate_minibatches(np.array([["x"]]), np.zeros(1), 1)


def test_a_failed_call_does_not_consume_randomness():
    generator = rng(11)
    with pytest.raises(TypeError):
        iterate_minibatches(*paired_data(10), 3, random_generator=generator, drop_last="no")
    labels = np.concatenate([y for _, y in iterate_minibatches(*paired_data(10), 3, random_generator=generator)])
    np.testing.assert_array_equal(labels, rng(11).permutation(10))


# =============================================================================
# 4. No modification, no shared memory
# =============================================================================
def read_only(array):
    array = np.array(array)
    array.flags.writeable = False
    return array


def test_arguments_are_never_modified():
    X, y = paired_data(15)
    X, y = read_only(X), read_only(y)
    labels = read_only([2, 0, 1])
    X_copy, y_copy = X.copy(), y.copy()
    one_hot(labels, 3)
    train_test_split(X, y, 0.2, random_generator=rng())
    for _ in iterate_minibatches(X, y, 4, random_generator=rng()):
        pass
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    np.testing.assert_array_equal(labels, [2, 0, 1])


def test_outputs_never_share_memory_with_the_inputs():
    X, y = paired_data(15)
    for part in train_test_split(X, y, 0.2, random_generator=rng()):
        assert not np.shares_memory(part, X) and not np.shares_memory(part, y)
    for batches in (iterate_minibatches(X, y, 15), iterate_minibatches(X, y, 4, random_generator=rng())):
        for X_batch, y_batch in batches:
            assert not np.shares_memory(X_batch, X) and not np.shares_memory(y_batch, y)


def test_modifying_a_batch_does_not_change_the_data():
    X, y = paired_data(6)
    X_before = X.copy()
    for X_batch, y_batch in iterate_minibatches(X, y, 6):
        X_batch[:] = -1.0
        y_batch[:] = -1
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(y, np.arange(6))


# =============================================================================
# 5. Link to training
# =============================================================================
def full_and_batch_gradients(batch_size, seed):
    g = rng(seed)
    network = Network([
        Dense(3, 5, random_generator=g, bias_initializer=RandomNormal(0.0, 0.3)), Tanh(),
        Dense(5, 4, random_generator=g, bias_initializer=RandomNormal(0.0, 0.3)), Softmax(),
    ])
    X = g.normal(size=(23, 3))
    labels = g.integers(0, 4, size=23)
    loss = SparseCategoricalCrossentropy()

    network.backward(loss.gradient(labels, network.forward(X)))
    full = [p.grad for p in network.parameters]

    weighted_sum = [np.zeros_like(grad) for grad in full]
    for X_batch, y_batch in iterate_minibatches(X, labels, batch_size, random_generator=g):
        network.backward(loss.gradient(y_batch, network.forward(X_batch)))
        weight = len(y_batch) / len(X)
        weighted_sum = [total + weight * p.grad for total, p in zip(weighted_sum, network.parameters)]
    return full, weighted_sum


@pytest.mark.parametrize("batch_size", [1, 4, 7, 23])
@pytest.mark.parametrize("seed", [0, 1])
def test_batch_gradients_weighted_by_batch_size_add_up_to_the_full_gradient(batch_size, seed):
    """grad L = sum_b (n_b / N) grad L_b, because the loss is a mean over samples."""
    full, weighted_sum = full_and_batch_gradients(batch_size, seed)
    for expected, actual in zip(full, weighted_sum):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-16)


def test_plain_average_of_batch_gradients_is_wrong_when_the_last_batch_is_smaller():
    """Why the weights n_b / N matter: an unweighted mean over-weights the small last batch."""
    g = rng(12)
    layer = Dense(2, 1, random_generator=g)
    X, Y = g.normal(size=(10, 2)), g.normal(size=(10, 1))
    layer.forward(X)
    layer.backward(MSE().gradient(Y, layer.forward(X)))
    full = layer.weights.grad
    grads = []
    for X_batch, Y_batch in iterate_minibatches(X, Y, 4):
        layer.backward(MSE().gradient(Y_batch, layer.forward(X_batch)))
        grads.append(layer.weights.grad)
    assert not np.allclose(np.mean(grads, axis=0), full, rtol=1e-6)


# =============================================================================
# 6. DataLoader
# =============================================================================
def loader_labels(loader):
    """The y batches of one pass, as lists."""
    return [y_batch.tolist() for _, y_batch in loader]


def test_dataloader_hand_example():
    X = np.arange(10, dtype=np.uint8).reshape(5, 2)
    batches = list(DataLoader(X, [0, 1, 2, 3, 4], batch_size=2))
    expected = [([[0, 1], [2, 3]], [0, 1]), ([[4, 5], [6, 7]], [2, 3]), ([[8, 9]], [4])]
    assert len(batches) == 3
    for (X_batch, y_batch), (X_expected, y_expected) in zip(batches, expected):
        assert X_batch.dtype == np.float64
        np.testing.assert_array_equal(X_batch, X_expected)
        np.testing.assert_array_equal(y_batch, y_expected)


@pytest.mark.parametrize("n_samples, batch_size, sizes, sizes_drop_last", [
    (10, 3, [3, 3, 3, 1], [3, 3, 3]), (10, 5, [5, 5], [5, 5]), (10, 10, [10], [10]),
    (10, 11, [10], []), (10, 1, [1] * 10, [1] * 10), (1, 4, [1], []),
])
@pytest.mark.parametrize("shuffle", [False, True])
def test_dataloader_batch_sizes_and_len(n_samples, batch_size, sizes, sizes_drop_last, shuffle):
    generator = rng() if shuffle else None
    for drop_last, expected in [(False, sizes), (True, sizes_drop_last)]:
        loader = DataLoader(*paired_data(n_samples), batch_size, random_generator=generator, drop_last=drop_last)
        assert [len(y) for _, y in loader] == expected
        assert len(loader) == len(expected)


def test_dataloader_len_of_large_numbers_is_exact():
    """-(-N // b) is the ceiling without floats; the check uses a broadcast view, no memory."""
    N = 2**53 + 1                                      # not representable as a float
    X = np.broadcast_to(np.zeros(1, dtype=np.uint8), (N, 1))
    loader = DataLoader(X, np.broadcast_to(np.int8(0), (N,)), batch_size=2)
    assert len(loader) == 2**52 + 1
    assert len(DataLoader(X, np.broadcast_to(np.int8(0), (N,)), batch_size=2, drop_last=True)) == 2**52


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("batch_size", [1, 3, 7, 50])
def test_dataloader_every_row_appears_once_per_pass_and_stays_paired(seed, batch_size):
    loader = DataLoader(*paired_data(23), batch_size, random_generator=rng(seed))
    for _ in range(3):
        batches = list(loader)
        for X_batch, y_batch in batches:
            assert_paired(X_batch, y_batch)
        assert sorted(np.concatenate([y for _, y in batches]).tolist()) == list(range(23))


def test_dataloader_without_a_generator_keeps_the_order_in_every_pass():
    loader = DataLoader(*paired_data(7), 3)
    assert loader_labels(loader) == loader_labels(loader) == [[0, 1, 2], [3, 4, 5], [6]]


def test_dataloader_draws_a_new_permutation_on_every_pass():
    loader = DataLoader(*paired_data(10), 10, random_generator=rng(3))
    passes = [loader_labels(loader)[0] for _ in range(3)]
    reference = rng(3)
    assert passes == [reference.permutation(10).tolist() for _ in range(3)]
    assert passes[0] != passes[1]


def test_dataloader_gives_the_same_batches_as_iterate_minibatches():
    """Same seed, same permutation per pass: the two are interchangeable in a training loop."""
    X, y = paired_data(25)
    X = X.astype(np.float32)
    loader = DataLoader(X, y, 4, random_generator=rng(8), drop_last=True)
    reference = rng(8)
    for _ in range(3):
        for (a, b), (c, d) in zip(loader, iterate_minibatches(X, y, 4, random_generator=reference, drop_last=True),
                                  strict=True):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
            assert a.dtype == c.dtype == np.float64


def test_dataloader_draws_the_order_at_the_first_batch():
    """iter() alone draws nothing; an abandoned pass after one batch draws exactly one permutation."""
    generator = rng(5)
    loader = DataLoader(*paired_data(10), 10, random_generator=generator)
    iter(loader)
    assert loader_labels(loader) == [rng(5).permutation(10).tolist()]


def test_dataloader_same_seed_gives_the_same_sequence_of_passes():
    def passes(seed):
        loader = DataLoader(*paired_data(12), 5, random_generator=rng(seed))
        return [loader_labels(loader) for _ in range(3)]

    assert passes(4) == passes(4)
    assert passes(4) != passes(5)


def test_dataloader_does_not_touch_the_global_random_state():
    np.random.seed(4)
    before = np.random.get_state()[1].copy()
    list(DataLoader(*paired_data(10), 3, random_generator=rng()))
    np.testing.assert_array_equal(np.random.get_state()[1], before)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.bool_, np.float32, np.float64])
def test_dataloader_converts_x_batches_to_float64_and_keeps_y_dtype(dtype):
    X = (np.arange(24).reshape(6, 2, 2) % 3).astype(dtype)
    y = np.arange(6, dtype=np.uint8)
    for (X_batch, y_batch), indices in zip(DataLoader(X, y, 4), [slice(0, 4), slice(4, 6)]):
        assert X_batch.dtype == np.float64 and X_batch.shape[1:] == (2, 2)
        np.testing.assert_array_equal(X_batch, X[indices].astype(np.float64))
        assert y_batch.dtype == np.uint8


def test_dataloader_keeps_one_hot_targets():
    y = np.eye(3)[[2, 0, 1, 1]]
    batches = list(DataLoader(np.zeros((4, 2)), y, 3))
    np.testing.assert_array_equal(batches[0][1], y[:3])
    assert batches[1][1].shape == (1, 3)


def test_dataloader_stores_references_not_copies():
    X = np.arange(12, dtype=np.uint8).reshape(6, 2)
    y = np.arange(6)
    loader = DataLoader(X, y, 6)
    assert np.shares_memory(loader._X, X) and np.shares_memory(loader._y, y)
    X[0, 0] = 99                                       # documented: later changes are seen
    assert next(iter(loader))[0][0, 0] == 99.0


@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
def test_dataloader_batches_never_share_memory_with_the_data(dtype):
    """Also for float64 X, where astype(copy=False) returns the indexed copy itself."""
    X, y = paired_data(8)
    X = X.astype(dtype)
    X_before, y_before = X.copy(), y.copy()
    for X_batch, y_batch in DataLoader(X, y, 3, random_generator=rng()):
        assert not np.shares_memory(X_batch, X) and not np.shares_memory(y_batch, y)
        X_batch[:] = -1
        y_batch[:] = -1
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)


def test_dataloader_never_modifies_its_arguments():
    X, y = paired_data(9)
    X, y = read_only(X.astype(np.float32)), read_only(y)
    X_copy, y_copy = X.copy(), y.copy()
    for _ in DataLoader(X, y, 4, random_generator=rng(), transform=lambda Z: Z * 2):
        pass
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)


def test_dataloader_converts_only_one_batch_at_a_time():
    """uint8 data of 4 MB would be 32 MB as float64; a pass must allocate about one batch."""
    X = np.zeros((40_000, 100), dtype=np.uint8)
    y = np.zeros(40_000, dtype=np.uint8)
    loader = DataLoader(X, y, 50, random_generator=rng(), transform=lambda Z: Z / 255)
    tracemalloc.start()
    try:
        for _ in loader:
            pass
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # The permutation (320 kB) plus a few float64 batches (40 kB each); far below X as float64.
    assert peak < 1_000_000
    assert peak < X.size * 8 / 30


def test_dataloader_transform_is_applied_to_float64_batches():
    seen = []

    def transform(X_batch):
        seen.append(X_batch.dtype)
        return X_batch / 255

    X = np.array([[0, 255], [51, 102], [255, 0]], dtype=np.uint8)
    batches = list(DataLoader(X, [0, 1, 2], 2, transform=transform))
    assert seen == [np.float64, np.float64]
    np.testing.assert_allclose(batches[0][0], [[0.0, 1.0], [0.2, 0.4]], rtol=1e-15)
    np.testing.assert_allclose(batches[1][0], [[1.0, 0.0]], rtol=1e-15)


def test_dataloader_transform_may_change_the_columns_and_its_result_becomes_float64():
    X = np.arange(6).reshape(3, 2)
    batches = list(DataLoader(X, [0, 1, 2], 3, transform=lambda Z: Z.sum(axis=1, keepdims=True).astype(np.int64)))
    X_batch = batches[0][0]
    assert X_batch.dtype == np.float64
    np.testing.assert_array_equal(X_batch, [[1.0], [5.0], [9.0]])


@pytest.mark.parametrize("transform, error, message", [
    (lambda Z: Z[:1], ValueError, "transform must keep the number of rows: got 1 rows from a batch of 2"),
    (lambda Z: np.concatenate([Z, Z]), ValueError, "got 4 rows from a batch of 2"),
    (lambda Z: Z.sum(), ValueError, "got no rows from a batch of 2"),
    (lambda Z: np.array(["a", "b"]), TypeError, "expected real numbers for the transformed batch"),
    (lambda Z: None, TypeError, "expected real numbers for the transformed batch"),
], ids=["fewer_rows", "more_rows", "scalar", "strings", "None"])
def test_dataloader_checks_the_result_of_the_transform(transform, error, message):
    with pytest.raises(error, match=message):
        list(DataLoader(np.zeros((4, 3)), np.zeros(4), 2, transform=transform))


def test_dataloader_last_batch_is_checked_too():
    """The transform is checked against the size of each batch, also the smaller last one."""
    with pytest.raises(ValueError, match="got 2 rows from a batch of 1"):
        list(DataLoader(np.zeros((5, 3)), np.zeros(5), 2, transform=lambda Z: np.zeros((2, 3))))


def test_dataloader_properties_are_read_only():
    loader = DataLoader(*paired_data(7), np.int64(3), drop_last=np.True_)
    assert loader.batch_size == 3 and type(loader.batch_size) is int
    assert loader.drop_last is True
    assert loader.n_samples == 7
    assert loader.shuffle is False and DataLoader([[1]], [1], random_generator=rng()).shuffle is True
    for name in ["batch_size", "drop_last", "n_samples", "shuffle"]:
        with pytest.raises(AttributeError):
            setattr(loader, name, 1)


@pytest.mark.parametrize("kwargs, expected", [
    ({}, "DataLoader(n_samples=7, batch_size=32, shuffle=False, drop_last=False)"),
    ({"batch_size": 3, "random_generator": rng(), "drop_last": True, "transform": abs},
     "DataLoader(n_samples=7, batch_size=3, shuffle=True, drop_last=True)"),
])
def test_dataloader_repr(kwargs, expected):
    assert repr(DataLoader(*paired_data(7), **kwargs)) == expected


@pytest.mark.parametrize("kwargs, error, message", [
    ({"batch_size": 0}, ValueError, "batch_size must be positive"),
    ({"batch_size": -3}, ValueError, "batch_size must be positive"),
    ({"batch_size": 2.0}, TypeError, "batch_size must be an integer"),
    ({"batch_size": True}, TypeError, "batch_size must be an integer"),
    ({"random_generator": 0}, TypeError, "random_generator must be a np.random.Generator"),
    ({"random_generator": np.random.RandomState(0)}, TypeError, "np.random.Generator"),
    ({"drop_last": 1}, TypeError, "drop_last must be a bool, got int"),
    ({"drop_last": None}, TypeError, "drop_last must be a bool, got NoneType"),
    ({"transform": 5}, TypeError, "transform must be callable or None, got int"),
    ({"transform": "x / 255"}, TypeError, "transform must be callable or None, got str"),
], ids=["zero", "negative", "float", "bool", "int_seed", "RandomState", "drop_last_int", "drop_last_None",
        "transform_int", "transform_str"])
def test_dataloader_invalid_arguments(kwargs, error, message):
    with pytest.raises(error, match=message):
        DataLoader(*paired_data(10), **kwargs)


@pytest.mark.parametrize("X, y, error, message", [
    (np.zeros((4, 2)), np.zeros(3), ValueError, "X has 4 rows but y has 3"),
    (np.float64(1.0), np.zeros(1), ValueError, "at least one dimension"),
    (np.zeros((1, 2)), np.float64(1.0), ValueError, "at least one dimension"),
    (np.zeros((0, 2)), np.zeros(0), ValueError, "needs at least one sample"),
    (np.array([["x"]]), np.zeros(1), TypeError, "expected real numbers for X, got an array of dtype <U1"),
    (np.array([[1 + 2j]]), np.zeros(1), TypeError, "expected real numbers for X"),
    (np.array([[None]]), np.zeros(1), TypeError, "expected real numbers for X"),
], ids=["lengths", "scalar_X", "scalar_y", "empty", "strings", "complex", "objects"])
def test_dataloader_invalid_data(X, y, error, message):
    with pytest.raises(error, match=message):
        DataLoader(X, y)


def test_dataloader_checks_the_arguments_in_order():
    """Data first, then batch_size, random_generator, drop_last, transform."""
    cases = [
        ({"X": np.array([["x"]]), "y": [1, 2]}, "expected real numbers"),
        ({"X": np.zeros((2, 1)), "y": [1]}, "X has 2 rows"),
        ({}, "batch_size"),
        ({"batch_size": 2}, "random_generator"),
        ({"batch_size": 2, "random_generator": None}, "drop_last"),
        ({"batch_size": 2, "random_generator": None, "drop_last": False}, "transform"),
    ]
    bad = {"X": np.zeros((2, 1)), "y": [1, 2], "batch_size": 0, "random_generator": 1,
           "drop_last": "no", "transform": 3}
    for overrides, message in cases:
        with pytest.raises((TypeError, ValueError), match=message):
            DataLoader(**{**bad, **overrides})


def test_dataloader_failed_construction_does_not_consume_randomness():
    generator = rng(11)
    with pytest.raises(TypeError):
        DataLoader(*paired_data(10), 3, random_generator=generator, transform=7)
    labels = np.concatenate([y for _, y in DataLoader(*paired_data(10), 3, random_generator=generator)])
    np.testing.assert_array_equal(labels, rng(11).permutation(10))


def test_training_with_a_dataloader_equals_training_with_iterate_minibatches():
    def train(batches_per_epoch):
        g = rng(2)
        network = Network([Dense(3, 4, random_generator=g), Tanh(), Dense(4, 1, random_generator=g)])
        for batches in batches_per_epoch:
            for X_batch, y_batch in batches:
                network.backward(MSE().gradient(y_batch, network.forward(X_batch, training=True)))
                for parameter in network.parameters:
                    parameter.value = parameter.value - 0.05 * parameter.grad
                    parameter.grad = None
        return [p.value for p in network.parameters]

    X = (rng(3).uniform(0, 255, size=(30, 3))).astype(np.uint8)
    y = rng(4).normal(size=(30, 1))
    loader = DataLoader(X, y, 8, random_generator=rng(6), transform=lambda Z: Z / 255)
    reference = rng(6)
    X_scaled = X / 255
    with_loader = train([loader] * 3)
    with_function = train([iterate_minibatches(X_scaled, y, 8, random_generator=reference) for _ in range(3)])
    for a, b in zip(with_loader, with_function):
        np.testing.assert_array_equal(a, b)
