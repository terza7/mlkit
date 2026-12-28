"""mlkit: a small machine learning library built on NumPy only.

Modules:
    mlkit.data                           train_test_split, mini-batches, DataLoader
    mlkit.losses                         loss functions
    mlkit.metrics                        accuracy, F1, ROC-AUC, ...
    mlkit.optimizers                     SGD, AdaGrad, RMSProp, Adam, AdamW
    mlkit.parameter                      Parameter (a trainable array and its gradient)
    mlkit.regularizers                   L1 and L2 weight penalties
    mlkit.neural_network.activations     activation functions
    mlkit.neural_network.initializers    weight initializers
    mlkit.neural_network.layers          Dense, Dropout
    mlkit.neural_network.network         Network (ordered layers, forward/backward)
    mlkit.neural_network.module          Module (free-form forward), add, concat, no_grad
    mlkit.neural_network.training        fit, evaluate, predict
"""

__version__ = "0.1.0"
