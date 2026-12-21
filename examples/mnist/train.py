"""Train the same network on MNIST with several optimizers and compare them.

    python examples/mnist/train.py                   # all optimizers, 10 epochs
    python examples/mnist/train.py adam sgd          # only these (names below)
    python examples/mnist/train.py --epochs 3        # quicker

Network: 784 -> 256 (ReLU) -> 128 (ReLU) -> 10 (Softmax), sparse categorical
cross-entropy, mini-batches of 64. Every optimizer starts from the same
initial weights and sees the batches in the same order, so the only
difference between the runs is the optimizer.

Every optimizer has its own learning rate: SGD multiplies the gradient by
it, while the adaptive optimizers (AdaGrad, RMSProp, Adam, AdamW) take steps
of about the learning rate in every element. The same number would be far
too small for one kind or far too large for the other (Adam with 0.1
diverges here), so each one uses a usual value for its kind.

The 60 000 training images are split into 54 000 for training and 6 000 for
validation; the comparison and the choice of the best optimizer use the
validation set only. The 10 000 test images are evaluated once per
optimizer, at the end, and reported for information: choosing by test
accuracy would make the reported accuracy optimistic.

The images stay uint8 in memory; every batch is converted to float64 and
scaled to [0, 1] when it is used (`DataLoader`).
"""

import argparse
import time

import numpy as np

from mlkit.data import DataLoader, train_test_split
from mlkit.losses import SparseCategoricalCrossentropy
from mlkit.metrics import accuracy, confusion_matrix
from mlkit.neural_network.activations import ReLU, Softmax
from mlkit.neural_network.initializers import HeNormal
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network
from mlkit.neural_network.training import fit, predict
from mlkit.optimizers import SGD, AdaGrad, Adam, AdamW, RMSProp
from mnist_data import load_mnist

SEED = 0
HIDDEN = (256, 128)
BATCH_SIZE = 64
EPOCHS = 10
VALIDATION_FRACTION = 0.1

# name -> (description, function that builds the optimizer for some parameters)
OPTIMIZERS = {
    "sgd": ("SGD, lr 0.1",
            lambda parameters: SGD(parameters, learning_rate=0.1)),
    "momentum": ("SGD + momentum 0.9, lr 0.01",
                 lambda parameters: SGD(parameters, learning_rate=0.01, momentum=0.9)),
    "nesterov": ("SGD + Nesterov 0.9, lr 0.01",
                 lambda parameters: SGD(parameters, learning_rate=0.01, momentum=0.9, nesterov=True)),
    "adagrad": ("AdaGrad, lr 0.01",
                lambda parameters: AdaGrad(parameters, learning_rate=0.01)),
    "rmsprop": ("RMSProp, lr 0.001",
                lambda parameters: RMSProp(parameters, learning_rate=0.001)),
    "adam": ("Adam, lr 0.001",
             lambda parameters: Adam(parameters, learning_rate=0.001)),
    "adamw": ("AdamW, lr 0.001, decay 0.01",
              lambda parameters: AdamW(parameters, learning_rate=0.001, weight_decay=0.01)),
}


def scale(X_batch):
    """Pixels 0-255 to [0, 1]."""
    return X_batch / 255


def build_network(random_generator):
    """784 -> HIDDEN[0] (ReLU) -> HIDDEN[1] (ReLU) -> 10 (Softmax).

    The hidden layers use He initialization: ReLU zeroes about half of its
    inputs, and He doubles the weight variance to keep the signal's scale.
    The output layer keeps the default Glorot initialization.
    """
    first, second = HIDDEN
    return Network([
        Dense(784, first, random_generator=random_generator, weight_initializer=HeNormal()),
        ReLU(),
        Dense(first, second, random_generator=random_generator, weight_initializer=HeNormal()),
        ReLU(),
        Dense(second, 10, random_generator=random_generator),
        Softmax(),
    ])


def most_confused_pairs(matrix, count=5):
    """The `count` largest off-diagonal entries: ``[(true, predicted, n), ...]``.

    Only actual mistakes (n > 0) are listed, so the list may be shorter than
    `count`. The diagonal (correct predictions) is never listed.

    Args:
        matrix (np.ndarray): Confusion matrix (K, K).
        count (int, optional): How many pairs at most. Default 5.

    Returns:
        list[tuple[int, int, int]]: Sorted by n, largest first.
    """
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    # Indices of the flattened matrix, largest count first; unravel_index
    # turns index i * K + j back into (i, j), the reverse of the encoding
    # in confusion_matrix.
    flat = np.argsort(errors, axis=None, kind="stable")[::-1][:count]
    true, predicted = np.unravel_index(flat, errors.shape)
    return [(int(i), int(j), int(errors[i, j])) for i, j in zip(true, predicted) if errors[i, j] > 0]


def train_one(name, train_data, val_loader, test_loader, y_test, epochs):
    """Train a fresh network with optimizer `name`; return its result.

    The initial weights and the batch order come from fixed seeds, the same
    for every optimizer.

    Args:
        name (str): Key of `OPTIMIZERS`.
        train_data (tuple): ``(X_train, y_train)``, uint8 images.
        val_loader, test_loader (DataLoader): In order, without shuffling.
        y_test (np.ndarray): Labels of the test images.
        epochs (int): Passes over the training data.

    Returns:
        dict: ``history`` (from `fit`), ``seconds``, ``test_accuracy`` and
        ``network``; all but ``seconds`` are None if training diverged.
    """
    description, make_optimizer = OPTIMIZERS[name]
    print(f"\n{description}")
    network = build_network(np.random.default_rng(SEED))
    optimizer = make_optimizer(network.parameters)
    train_loader = DataLoader(*train_data, BATCH_SIZE, random_generator=np.random.default_rng(SEED + 1),
                              transform=scale)
    start = time.perf_counter()
    try:
        history = fit(network, SparseCategoricalCrossentropy(), optimizer, train_loader, epochs=epochs,
                      validation_data=val_loader, metrics={"accuracy": accuracy}, verbose=True)
    except RuntimeError as error:          # fit reports divergence as RuntimeError
        print(f"  {error}")
        return {"history": None, "seconds": time.perf_counter() - start, "test_accuracy": None, "network": None}
    seconds = time.perf_counter() - start
    test_accuracy = accuracy(y_test, predict(network, test_loader))
    return {"history": history, "seconds": seconds, "test_accuracy": test_accuracy, "network": network}


def print_comparison(results, epochs):
    """Validation accuracy per epoch, then a summary row per optimizer."""
    width = max(len(OPTIMIZERS[name][0]) for name in results)
    print("\nvalidation accuracy per epoch")
    print(" " * width + "".join(f"{epoch:>8d}" for epoch in range(1, epochs + 1)))
    for name, result in results.items():
        cells = (["diverged".rjust(8)] if result["history"] is None
                 else [f"{value:8.4f}" for value in result["history"]["val_accuracy"]])
        print(OPTIMIZERS[name][0].ljust(width) + "".join(cells))

    print("\nsummary (best validation accuracy and its epoch; test accuracy for information)")
    print(f"{'':{width}}  train loss  best val  epoch  test acc  time")
    for name, result in results.items():
        history = result["history"]
        if history is None:
            print(f"{OPTIMIZERS[name][0]:{width}}  diverged after {result['seconds']:.0f} s")
            continue
        best = int(np.argmax(history["val_accuracy"]))
        print(f"{OPTIMIZERS[name][0]:{width}}  {history['loss'][-1]:10.4f}  {history['val_accuracy'][best]:8.4f}"
              f"  {best + 1:5d}  {result['test_accuracy']:8.4f}  {result['seconds']:4.0f} s")


def main():
    parser = argparse.ArgumentParser(description="Compare optimizers on MNIST.")
    parser.add_argument("optimizers", nargs="*", metavar="optimizer",
                        help=f"any of: {', '.join(OPTIMIZERS)} (default: all)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"default {EPOCHS}")
    arguments = parser.parse_args()
    unknown = [name for name in arguments.optimizers if name not in OPTIMIZERS]
    if unknown:
        parser.error(f"unknown optimizer {unknown[0]!r}; choose from {', '.join(OPTIMIZERS)}")
    if arguments.epochs < 1:
        parser.error("--epochs must be at least 1")
    # Each optimizer once, in the given order.
    names = list(dict.fromkeys(arguments.optimizers)) or list(OPTIMIZERS)

    X_train, y_train, X_test, y_test = load_mnist()
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, VALIDATION_FRACTION, random_generator=np.random.default_rng(SEED))
    print(f"{len(X_train)} training, {len(X_val)} validation, {len(X_test)} test images")
    val_loader = DataLoader(X_val, y_val, 1024, transform=scale)
    test_loader = DataLoader(X_test, y_test, 1024, transform=scale)

    results, best_name, best_network = {}, None, None
    for name in names:
        result = train_one(name, (X_train, y_train), val_loader, test_loader, y_test, arguments.epochs)
        # Only the best network so far is kept, for the confusion matrix at the
        # end; the others are dropped, so at most two networks are in memory.
        network = result.pop("network")
        if network is not None and (best_name is None or max(result["history"]["val_accuracy"])
                                    > max(results[best_name]["history"]["val_accuracy"])):
            best_name, best_network = name, network
        results[name] = result

    print_comparison(results, arguments.epochs)
    if best_network is None:
        return
    print(f"\nbest by validation accuracy: {OPTIMIZERS[best_name][0]}")
    matrix = confusion_matrix(y_test, predict(best_network, test_loader), 10)
    print("its confusion matrix on the test set (rows: true digit, columns: predicted digit):")
    print(matrix)
    print("most frequent mistakes:")
    for true, predicted, n in most_confused_pairs(matrix):
        print(f"  {true} predicted as {predicted}: {n} times")


if __name__ == "__main__":
    main()
