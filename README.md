# mlkit

A small machine learning library built on NumPy only. Every gradient is
derived in the documentation (`docs/`, LaTeX) and checked against finite
differences in the tests.

Contents so far:

- losses: MSE, MAE, Huber, binary / categorical / sparse categorical
  cross-entropy, binary and categorical hinge
- activations: Linear, ReLU, LeakyReLU, ELU, SELU, Sigmoid, Tanh, Softplus,
  Swish, GELU, Softmax
- initializers: Zeros, RandomNormal, RandomUniform, LeCun / He / Glorot
  (normal and uniform)
- `Parameter`, the `Dense` and `Dropout` layers, the `Network` container and `Module` for
  networks with a free-form `forward` (skip connections, branches, shared
  layers)
- regularization: `Dropout`, `L1` and `L2` weight penalties
- optimizers: SGD (momentum, Nesterov), AdaGrad, RMSProp, Adam, AdamW;
  parameter groups with their own settings
- data: `train_test_split`, mini-batches, `DataLoader`; metrics; training
  with `fit`, `evaluate`, `predict`

## Installation

Requires Python 3.10 or newer. NumPy is installed automatically.

```
pip install git+https://github.com/terza7/mlkit
```

A specific commit or tag can be pinned with `@<ref>`, e.g.
`pip install git+https://github.com/terza7/mlkit@main`. To update an
existing installation, add `--upgrade --force-reinstall`.

For development (editable install with pytest):

```
git clone https://github.com/terza7/mlkit
cd mlkit
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
```

## Example

A two-layer classifier trained with plain gradient descent:

```python
import numpy as np

from mlkit.losses import CategoricalCrossentropy
from mlkit.neural_network.activations import ReLU, Softmax
from mlkit.neural_network.layers import Dense
from mlkit.neural_network.network import Network

rng = np.random.default_rng(0)

# Three clusters of 2-D points.
centers = np.array([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])
labels = np.repeat(np.arange(3), 50)
X = centers[labels] + 0.7 * rng.normal(size=(150, 2))
Y = np.eye(3)[labels]                       # one-hot targets

network = Network([
    Dense(2, 16, random_generator=rng), ReLU(),
    Dense(16, 3, random_generator=rng), Softmax(),
])
loss = CategoricalCrossentropy()

for epoch in range(200):
    probabilities = network.forward(X, training=True)
    network.backward(loss.gradient(Y, probabilities))   # fills every parameter.grad
    for parameter in network.parameters:
        parameter.value = parameter.value - 0.5 * parameter.grad

probabilities = network.forward(X)
print("loss:", loss.value(Y, probabilities))
print("accuracy:", np.mean(probabilities.argmax(axis=1) == labels))
```

## Conventions

- Batches are row-major: one sample per row. Everything is float64.
- The loss averages over the batch; layers sum over it.
- All randomness comes from an explicit `np.random.Generator`.
- Errors: `ValueError` for bad shapes or values, `TypeError` for wrong
  types, `RuntimeError` for a wrong call order (e.g. `backward` before
  `forward`).

## Documentation

The derivations and design decisions are in `docs/main.tex`; build the PDF
with `latexmk -pdf main.tex` inside `docs/`.
