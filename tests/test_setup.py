"""
Smoke test: the package is installed and NumPy works as expected
"""

import numpy as np
import mlkit

def test_package_imports_and_numpy_uses_float64():
    assert mlkit.__name__ == "mlkit"

    array = np.array([1.0, 2.0, 3.0])
    assert array.dtype == np.float64