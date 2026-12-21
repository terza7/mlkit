"""Train a two-layer network on MNIST and report the test accuracy.

    python examples/mnist/train.py

Network: 784 -> 128 (ReLU) -> 10 (Softmax), sparse categorical
cross-entropy, SGD. Expected: about 97 % test accuracy after 10 epochs.

The 60 000 training images are split into 54 000 for training and 6 000 for
validation; the validation set guides choices such as the learning rate.
The 10 000 test images are used once, at the very end: a test set that
influenced any choice would give an optimistic accuracy.
"""

import time

import numpy as np

from mlkit.data import train_test_split
from mlkit.losses import SparseCategoricalCrossentropy
from mlkit.metrics import accuracy, confusion_matrix
from mlkit.neural_network.activations import ReLU, Softmax
from mlkit.neural_network.initializers import HeNormal
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network
from mlkit.neural_network.training import fit, predict
from mlkit.optimizers import SGD
from mnist_data import load_mnist

SEED = 0
HIDDEN = 128
LEARNING_RATE = 0.1
BATCH_SIZE = 64
EPOCHS = 10
VALIDATION_FRACTION = 0.1


def build_network(random_generator):
    """784 -> HIDDEN (ReLU) -> 10 (Softmax).

    The first layer uses He initialization: ReLU zeroes about half of its
    inputs, and He doubles the weight variance to keep the signal's scale.
    The output layer keeps the default Glorot initialization.
    """
    return Network([
        Dense(784, 256, random_generator=random_generator, weight_initializer=HeNormal()),
        ReLU(),
        Dense(256, 128, random_generator=random_generator, weight_initializer=HeNormal()),
        ReLU(),
        Dense(HIDDEN, 10, random_generator=random_generator),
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


def main():
    rng = np.random.default_rng(SEED)
    X_train, y_train, X_test, y_test = load_mnist()
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, VALIDATION_FRACTION, random_generator=rng)
    print(f"{len(X_train)} training, {len(X_val)} validation, {len(X_test)} test images")

    network = build_network(rng)
    optimizer = SGD(network.parameters, learning_rate=LEARNING_RATE)
    start = time.perf_counter()
    fit(network, SparseCategoricalCrossentropy(), optimizer, X_train, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE, random_generator=rng,
        validation_data=(X_val, y_val), metrics={"accuracy": accuracy}, verbose=True)
    print(f"training took {time.perf_counter() - start:.1f} s")

    # The test set, once.
    probabilities = predict(network, X_test)
    print(f"test accuracy: {accuracy(y_test, probabilities):.4f}")
    matrix = confusion_matrix(y_test, probabilities, 10)
    print("confusion matrix (rows: true digit, columns: predicted digit):")
    print(matrix)
    print("most frequent mistakes:")
    for true, predicted, n in most_confused_pairs(matrix):
        print(f"  {true} predicted as {predicted}: {n} times")


if __name__ == "__main__":
    main()
