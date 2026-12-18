"""Tests of src/mlkit/neural_network/initializers.py.

Sections:
    1. Exact values: every initializer equals a direct call of the generator
       with the documented parameters (pins down the formulas bit for bit).
    2. Statistics of large samples: mean, variance, bounds, tails, kurtosis.
    3. Signal propagation through deep networks (why the variances matter).
    4. Randomness: reproducibility, the generator is advanced, global state untouched.
    5. Validation of shapes, generators and hyperparameters; the class contract.

Statistical tests use fixed seeds, so they are deterministic; their
tolerances are several standard errors wide, so they are not fragile either.
"""

import math

import numpy as np
import pytest

from mlkit.neural_network.initializers import (
    GlorotNormal, GlorotUniform, HeNormal, HeUniform, Initializer, KaimingNormal, KaimingUniform,
    LeCunNormal, LeCunUniform, RandomNormal, RandomUniform, VarianceScaling, XavierNormal,
    XavierUniform, Zeros,
)

VARIANCE = {   # class: (variance(fan_in, fan_out), distribution)
    LeCunNormal: (lambda fan_in, fan_out: 1 / fan_in, "normal"),
    LeCunUniform: (lambda fan_in, fan_out: 1 / fan_in, "uniform"),
    HeNormal: (lambda fan_in, fan_out: 2 / fan_in, "normal"),
    HeUniform: (lambda fan_in, fan_out: 2 / fan_in, "uniform"),
    GlorotNormal: (lambda fan_in, fan_out: 2 / (fan_in + fan_out), "normal"),
    GlorotUniform: (lambda fan_in, fan_out: 2 / (fan_in + fan_out), "uniform"),
}
SCALING = [pytest.param(cls, id=cls.__name__) for cls in VARIANCE]
ALL_FACTORIES = [pytest.param(cls, id=cls.__name__) for cls in VARIANCE] + [
    pytest.param(Zeros, id="Zeros"),
    pytest.param(RandomNormal, id="RandomNormal"),
    pytest.param(RandomUniform, id="RandomUniform"),
    pytest.param(lambda: RandomNormal(3.0, 0.5), id="RandomNormal_3_0.5"),
    pytest.param(lambda: RandomUniform(2.0, 7.0), id="RandomUniform_2_7"),
]
RANDOM_FACTORIES = [param for param in ALL_FACTORIES if param.id != "Zeros"]
SHAPES = [(1, 1), (1, 7), (7, 1), (3, 5), (64, 32), (10, 1000), (1000, 10)]


def rng(seed=0):
    return np.random.default_rng(seed)


# =============================================================================
# 1. Exact values
# =============================================================================
@pytest.mark.parametrize("cls", SCALING)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_variance_scaling_equals_the_direct_generator_call(cls, shape):
    variance_of, distribution = VARIANCE[cls]
    variance = variance_of(*shape)
    if distribution == "normal":
        expected = rng(5).normal(0.0, math.sqrt(variance), size=shape)
    else:
        limit = math.sqrt(3 * variance)
        expected = rng(5).uniform(-limit, limit, size=shape)
    np.testing.assert_array_equal(cls()(shape, rng(5)), expected)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_random_normal_and_uniform_equal_the_direct_generator_call(shape):
    np.testing.assert_array_equal(RandomNormal(1.5, 0.2)(shape, rng(1)), rng(1).normal(1.5, 0.2, size=shape))
    np.testing.assert_array_equal(RandomUniform(-3.0, 4.0)(shape, rng(2)), rng(2).uniform(-3.0, 4.0, size=shape))


def test_defaults_of_random_normal_and_uniform():
    np.testing.assert_array_equal(RandomNormal()((4, 3), rng(3)), rng(3).normal(0.0, 0.05, size=(4, 3)))
    np.testing.assert_array_equal(RandomUniform()((4, 3), rng(3)), rng(3).uniform(-0.05, 0.05, size=(4, 3)))


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_zeros_gives_zeros(shape):
    np.testing.assert_array_equal(Zeros()(shape, rng()), np.zeros(shape))


@pytest.mark.parametrize("shape, limit", [((6, 4), math.sqrt(6 / 10)), ((3, 3), 1.0), ((50, 70), math.sqrt(6 / 120))])
def test_glorot_uniform_limit_is_sqrt_six_over_fan_sum(shape, limit):
    values = GlorotUniform()(shape, rng(4))
    np.testing.assert_array_equal(values, rng(4).uniform(-limit, limit, size=shape))


def test_he_uniform_limit_is_sqrt_six_over_fan_in():
    np.testing.assert_array_equal(HeUniform()((24, 5), rng(6)), rng(6).uniform(-0.5, 0.5, size=(24, 5)))


def test_lecun_and_he_ignore_fan_out_and_glorot_uses_both():
    narrow_std = np.std(LeCunNormal()((100, 3000), rng(8)))
    wide_std = np.std(LeCunNormal()((100, 30), rng(8)))
    assert narrow_std == pytest.approx(wide_std, rel=0.05)
    assert np.std(GlorotNormal()((100, 3000), rng(8))) < 0.5 * np.std(GlorotNormal()((100, 30), rng(8)))


# =============================================================================
# 2. Statistics of large samples
# =============================================================================
STAT_SHAPE = (400, 600)   # 240 000 samples
N_STAT = 400 * 600


@pytest.mark.parametrize("cls", SCALING)
@pytest.mark.parametrize("shape", [(400, 600), (1500, 160)], ids=str)
def test_variance_scaling_sample_mean_and_variance(cls, shape):
    variance_of, distribution = VARIANCE[cls]
    variance = variance_of(*shape)
    values = cls()(shape, rng(11))
    n = values.size
    assert abs(values.mean()) < 5 * math.sqrt(variance / n)
    # Relative standard error of the sample variance: sqrt(2/n) (normal), sqrt(0.8/n) (uniform).
    relative_error = math.sqrt((2.0 if distribution == "normal" else 0.8) / n)
    assert values.var() == pytest.approx(variance, rel=5 * relative_error)


@pytest.mark.parametrize("cls", [c for c in VARIANCE if VARIANCE[c][1] == "uniform"], ids=lambda c: c.__name__)
@pytest.mark.parametrize("shape", [(400, 600), (2, 3), (1, 1)], ids=str)
def test_uniform_initializers_stay_inside_their_limit_and_nearly_reach_it(cls, shape):
    limit = math.sqrt(3 * VARIANCE[cls][0](*shape))
    values = cls()(shape, rng(12))
    assert np.all(values >= -limit) and np.all(values < limit)
    if values.size > 1000:
        assert values.max() > 0.999 * limit and values.min() < -0.999 * limit


@pytest.mark.parametrize("cls", [c for c in VARIANCE if VARIANCE[c][1] == "normal"], ids=lambda c: c.__name__)
def test_normal_initializers_are_not_truncated(cls):
    """About 4.55% of normal samples lie beyond 2 sigma and 0.27% beyond 3 sigma."""
    std = math.sqrt(VARIANCE[cls][0](*STAT_SHAPE))
    values = cls()(STAT_SHAPE, rng(13))
    assert np.mean(np.abs(values) > 2 * std) == pytest.approx(0.0455, abs=0.003)
    assert np.mean(np.abs(values) > 3 * std) == pytest.approx(0.0027, abs=0.0008)


@pytest.mark.parametrize("cls", SCALING)
def test_kurtosis_distinguishes_normal_from_uniform(cls):
    """E[w^4] / E[w^2]^2 is 3 for a normal and 9/5 for a uniform distribution."""
    values = cls()(STAT_SHAPE, rng(14))
    kurtosis = np.mean(values ** 4) / np.mean(values ** 2) ** 2
    assert kurtosis == pytest.approx(3.0 if VARIANCE[cls][1] == "normal" else 1.8, rel=0.03)


def test_random_normal_and_uniform_statistics():
    normal = RandomNormal(3.0, 0.5)(STAT_SHAPE, rng(15))
    assert normal.mean() == pytest.approx(3.0, abs=5 * 0.5 / math.sqrt(N_STAT))
    assert normal.std() == pytest.approx(0.5, rel=0.01)
    uniform = RandomUniform(2.0, 7.0)(STAT_SHAPE, rng(16))
    assert np.all((uniform >= 2.0) & (uniform < 7.0))
    assert uniform.mean() == pytest.approx(4.5, abs=0.02)
    assert uniform.var() == pytest.approx(25 / 12, rel=0.01)


@pytest.mark.parametrize("cls", SCALING)
def test_entries_are_uncorrelated(cls):
    values = cls()(STAT_SHAPE, rng(17))
    correlation = np.corrcoef(values[:, :-1].ravel(), values[:, 1:].ravel())[0, 1]
    assert abs(correlation) < 5 / math.sqrt(values.size)


# =============================================================================
# 3. Signal propagation through deep networks
# =============================================================================
def propagate(initializer, activation, width=200, depth=30, seed=21):
    """Mean second moment of the pre-activations after every layer of a deep MLP."""
    generator = rng(seed)
    signal = generator.standard_normal((1000, width))
    moments = []
    for _ in range(depth):
        pre_activation = signal @ initializer((width, width), generator)
        moments.append(np.mean(pre_activation ** 2))
        signal = activation(pre_activation)
    return np.array(moments)


relu = lambda z: np.maximum(z, 0.0)
identity = lambda z: z


@pytest.mark.parametrize("cls", [HeNormal, HeUniform], ids=lambda c: c.__name__)
def test_he_keeps_the_signal_of_a_deep_relu_network(cls):
    """Pre-activations keep a second moment of about 2 (ReLU halves it, He doubles it)."""
    moments = propagate(cls(), relu)
    assert np.all((moments > 0.5) & (moments < 4.0))
    assert np.median(moments[1:] / moments[:-1]) == pytest.approx(1.0, rel=0.1)


def test_lecun_lets_a_deep_relu_signal_vanish_by_one_half_per_layer():
    moments = propagate(LeCunNormal(), relu)
    ratios = moments[1:] / moments[:-1]
    assert np.median(ratios) == pytest.approx(0.5, rel=0.1)
    assert moments[-1] < 1e-6


@pytest.mark.parametrize("cls", [LeCunNormal, LeCunUniform, GlorotNormal, GlorotUniform], ids=lambda c: c.__name__)
def test_lecun_and_square_glorot_keep_the_signal_of_a_deep_linear_network(cls):
    """For square layers Glorot equals LeCun: 2 / (n + n) = 1 / n."""
    moments = propagate(cls(), identity)
    assert np.all((moments > 0.5) & (moments < 2.0))


@pytest.mark.parametrize("initializer, vanishes", [(RandomNormal(0.0, 0.01), True), (RandomNormal(0.0, 1.0), False)],
                         ids=["too_small", "too_large"])
def test_a_fixed_scale_makes_a_deep_signal_vanish_or_explode(initializer, vanishes):
    moments = propagate(initializer, identity, depth=15)   # factor 200 * std^2 per layer
    assert (moments[-1] < 1e-20) if vanishes else (moments[-1] > 1e20)


def test_glorot_balances_forward_and_backward_variance_for_unequal_fans():
    """Forward factor fan_in s^2 and backward factor fan_out s^2 multiply to < 1 only around 1."""
    fan_in, fan_out = 100, 400
    weights = GlorotNormal()((fan_in, fan_out), rng(22))
    forward = fan_in * weights.var()
    backward = fan_out * weights.var()
    assert forward == pytest.approx(2 * fan_in / (fan_in + fan_out), rel=0.02)
    assert backward == pytest.approx(2 * fan_out / (fan_in + fan_out), rel=0.02)
    assert forward + backward == pytest.approx(2.0, rel=0.02)


# =============================================================================
# 4. Randomness
# =============================================================================
@pytest.mark.parametrize("factory", ALL_FACTORIES)
def test_same_seed_gives_identical_arrays(factory):
    np.testing.assert_array_equal(factory()((8, 5), rng(31)), factory()((8, 5), rng(31)))


@pytest.mark.parametrize("factory", RANDOM_FACTORIES)
def test_the_generator_is_advanced_so_consecutive_calls_differ(factory):
    generator = rng(32)
    first, second = factory()((8, 5), generator), factory()((8, 5), generator)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("factory", RANDOM_FACTORIES)
def test_different_seeds_give_different_arrays(factory):
    assert not np.array_equal(factory()((8, 5), rng(33)), factory()((8, 5), rng(34)))


def test_zeros_does_not_consume_randomness():
    generator = rng(35)
    Zeros()((4, 4), generator)
    assert generator.random() == rng(35).random()


@pytest.mark.parametrize("factory", ALL_FACTORIES)
def test_the_global_numpy_random_state_is_never_touched(factory):
    np.random.seed(1234)
    _, keys_before, position_before, *_ = np.random.get_state()
    factory()((20, 10), rng(36))
    _, keys_after, position_after, *_ = np.random.get_state()
    np.testing.assert_array_equal(keys_after, keys_before)
    assert position_after == position_before


# =============================================================================
# 5. Validation and the class contract
# =============================================================================
@pytest.mark.parametrize("factory", ALL_FACTORIES)
@pytest.mark.parametrize("shape", [(3, 4), [3, 4], (np.int64(3), np.uint8(4)), np.array([3, 4]), (10 ** 3, 1)],
                         ids=["tuple", "list", "numpy_ints", "array", "large"])
def test_valid_shapes_give_a_new_writable_float64_c_array(factory, shape):
    values = factory()(shape, rng())
    expected_shape = tuple(int(d) for d in shape)
    assert isinstance(values, np.ndarray) and values.dtype == np.float64
    assert values.shape == expected_shape and type(values.shape[0]) is int
    assert values.flags.writeable and values.flags.c_contiguous
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize("factory", ALL_FACTORIES)
def test_every_call_returns_a_new_array(factory):
    generator = rng(37)
    initializer = factory()
    first = initializer((3, 3), generator)
    second = initializer((3, 3), generator)
    assert first is not second and not np.shares_memory(first, second)


@pytest.mark.parametrize("factory", ALL_FACTORIES)
@pytest.mark.parametrize("bad_shape", [
    (3,), (3, 4, 5), (), 3, None, "34", (0, 3), (3, 0), (-1, 3), (3, -2), (3, 2.0), (3.0, 2),
    (True, 3), (3, False), (np.True_, 2), (3, "4"), (3, None), (np.float64(2), 3), ((3,), 4), {3: 4},
], ids=str)
def test_malformed_shapes_raise_value_error(factory, bad_shape):
    with pytest.raises(ValueError, match="shape must be"):
        factory()(bad_shape, rng())


@pytest.mark.parametrize("factory", ALL_FACTORIES)
@pytest.mark.parametrize("bad_generator", [None, 0, 42, np.random.RandomState(0), np.random, "rng",
                                           np.random.PCG64(0), np.random.SeedSequence(0)],
                         ids=["None", "zero", "int", "RandomState", "module", "str", "bit_generator", "seed_sequence"])
def test_anything_but_a_generator_raises_type_error(factory, bad_generator):
    with pytest.raises(TypeError, match="random_generator must be a np.random.Generator"):
        factory()((3, 4), bad_generator)


@pytest.mark.parametrize("factory", ALL_FACTORIES)
def test_shape_is_checked_before_the_generator(factory):
    with pytest.raises(ValueError, match="shape must be"):
        factory()((0, 3), None)


@pytest.mark.parametrize("kwargs, error, name", [
    ({"mean": float("nan")}, ValueError, "mean"), ({"mean": float("inf")}, ValueError, "mean"),
    ({"mean": "0"}, TypeError, "mean"), ({"mean": True}, TypeError, "mean"),
    ({"std": 0.0}, ValueError, "std"), ({"std": -0.1}, ValueError, "std"),
    ({"std": float("inf")}, ValueError, "std"), ({"std": None}, TypeError, "std"),
    ({"std": [0.1]}, TypeError, "std"),
])
def test_random_normal_validates_its_arguments(kwargs, error, name):
    with pytest.raises(error, match=name):
        RandomNormal(**kwargs)


@pytest.mark.parametrize("kwargs, error, message", [
    ({"low": 1.0, "high": 1.0}, ValueError, "high must be greater than low"),
    ({"low": 2.0, "high": 1.0}, ValueError, "high must be greater than low"),
    ({"low": -1e308, "high": 1e308}, ValueError, "high - low must be finite"),
    ({"low": float("-inf")}, ValueError, "low"), ({"high": float("nan")}, ValueError, "high"),
    ({"low": "0"}, TypeError, "low"), ({"high": False}, TypeError, "high"),
])
def test_random_uniform_validates_its_arguments(kwargs, error, message):
    with pytest.raises(error, match=message):
        RandomUniform(**kwargs)


def test_hyperparameters_are_stored_as_python_floats():
    normal, uniform = RandomNormal(np.int32(1), np.float32(0.5)), RandomUniform(-2, 3)
    assert (normal.mean, normal.std, uniform.low, uniform.high) == (1.0, 0.5, -2.0, 3.0)
    assert all(type(v) is float for v in (normal.mean, normal.std, uniform.low, uniform.high))


@pytest.mark.parametrize("cls", list(VARIANCE) + [Zeros], ids=lambda c: c.__name__)
def test_initializers_without_hyperparameters_reject_arguments(cls):
    with pytest.raises(TypeError):
        cls(2.0)


def test_aliases_are_the_same_classes():
    assert XavierNormal is GlorotNormal and XavierUniform is GlorotUniform
    assert KaimingNormal is HeNormal and KaimingUniform is HeUniform


@pytest.mark.parametrize("cls", list(VARIANCE) + [Zeros, RandomNormal, RandomUniform], ids=lambda c: c.__name__)
def test_every_initializer_is_an_initializer(cls):
    assert issubclass(cls, Initializer)
    assert callable(cls())


def test_base_class_hook_is_abstract():
    with pytest.raises(NotImplementedError):
        Initializer()((2, 2), rng())
    with pytest.raises(NotImplementedError):
        VarianceScaling()((2, 2), rng())


def test_variance_scaling_subclass_with_unknown_distribution_raises():
    class Truncated(VarianceScaling):
        _distribution = "truncated_normal"

        def _variance(self, fan_in, fan_out):
            return 1.0 / fan_in

    with pytest.raises(ValueError, match="unknown distribution 'truncated_normal'"):
        Truncated()((3, 3), rng())


def test_custom_variance_scaling_subclass_only_needs_two_attributes():
    class Quarter(VarianceScaling):
        _distribution = "normal"

        def _variance(self, fan_in, fan_out):
            return 0.25

    np.testing.assert_array_equal(Quarter()((5, 2), rng(40)), rng(40).normal(0.0, 0.5, size=(5, 2)))


def test_custom_initializer_inherits_validation_and_shape_check():
    class Ones(Initializer):
        def _generate(self, shape, random_generator):
            return np.ones(shape, dtype=np.int64)

    values = Ones()((2, 3), rng())
    assert values.dtype == np.float64
    np.testing.assert_array_equal(values, np.ones((2, 3)))
    with pytest.raises(ValueError, match="shape must be"):
        Ones()((2,), rng())

    class WrongShape(Initializer):
        def _generate(self, shape, random_generator):
            return np.zeros((shape[1], shape[0]))

    with pytest.raises(ValueError, match="WrongShape produced shape \\(3, 2\\), expected \\(2, 3\\)"):
        WrongShape()((2, 3), rng())
