"""Tests of src/mlkit/parameter.py.

Sections:
    1. Construction: copying, conversion, shapes, names.
    2. The value and grad setters: copies, exact shapes, failed sets change nothing.
    3. Read-only storage: in-place updates are impossible, assignment works.
    4. Identity, hashing, repr and slots.
"""

import numpy as np
import pytest

from mlkit.parameter import Parameter

VALID_VALUES = [
    pytest.param(3.5, id="0d_float"), pytest.param(7, id="0d_int"), pytest.param([1.0], id="one_element"),
    pytest.param([1, 2, 3], id="1d_ints"), pytest.param([[1.5, -2.0], [0.0, 4.0]], id="2d_list"),
    pytest.param(np.arange(24, dtype=np.int16).reshape(2, 3, 4), id="3d_int16"),
    pytest.param(np.float32([[0.5]]), id="float32"), pytest.param([True, False], id="bool"),
    pytest.param(np.asfortranarray(np.arange(6.0).reshape(2, 3)), id="fortran"),
    pytest.param(np.arange(12.0).reshape(3, 4)[:, ::2], id="non_contiguous"),
]


def weights(shape=(3, 2), seed=0, name="weights"):
    return Parameter(np.random.default_rng(seed).normal(size=shape), name)


# =============================================================================
# 1. Construction
# =============================================================================
@pytest.mark.parametrize("value", VALID_VALUES)
def test_value_is_a_read_only_c_ordered_float64_copy(value):
    parameter = Parameter(value, "p")
    expected = np.asarray(value, dtype=np.float64)
    np.testing.assert_array_equal(parameter.value, expected)
    assert parameter.value.dtype == np.float64 and parameter.shape == expected.shape
    assert parameter.value.flags.c_contiguous and not parameter.value.flags.writeable
    if isinstance(value, np.ndarray):
        assert not np.shares_memory(parameter.value, value)


def test_later_changes_to_the_source_do_not_reach_the_parameter():
    source = np.array([1.0, 2.0, 3.0])
    parameter = Parameter(source, "p")
    source[0] = 100.0
    np.testing.assert_array_equal(parameter.value, [1.0, 2.0, 3.0])


def test_a_float64_source_is_still_copied_and_stays_writable():
    source = np.zeros((2, 2))
    parameter = Parameter(source, "p")
    assert parameter.value is not source and source.flags.writeable


def test_read_only_source_is_accepted():
    source = np.ones(3)
    source.flags.writeable = False
    np.testing.assert_array_equal(Parameter(source, "p").value, np.ones(3))


def test_grad_starts_as_none():
    assert weights().grad is None


@pytest.mark.parametrize("empty", [[], np.zeros((0, 3)), np.zeros((3, 0)), np.zeros((2, 0, 4))], ids=str)
def test_empty_values_are_rejected(empty):
    with pytest.raises(ValueError, match="parameter 'bias' must not be empty"):
        Parameter(empty, "bias")


@pytest.mark.parametrize("bad", [["1.0"], [None], [1 + 2j], "abc", None, object()],
                         ids=["strings", "none_in_list", "complex", "str", "none", "object"])
def test_non_real_values_raise_type_error(bad):
    with pytest.raises(TypeError, match="expected real numbers for value"):
        Parameter(bad, "p")


def test_ragged_values_raise_value_error():
    with pytest.raises(ValueError):
        Parameter([[1.0, 2.0], [3.0]], "p")


@pytest.mark.parametrize("bad_name, error", [
    (None, TypeError), (3, TypeError), (b"weights", TypeError), (["w"], TypeError), ("", ValueError),
])
def test_name_must_be_a_non_empty_string(bad_name, error):
    with pytest.raises(error, match="name must"):
        Parameter([1.0], bad_name)


def test_name_is_checked_before_the_value():
    with pytest.raises(TypeError, match="name must be a string"):
        Parameter("not a number", None)


def test_nan_and_infinity_are_allowed_in_values_and_gradients():
    parameter = Parameter([np.nan, np.inf, -np.inf], "p")
    parameter.grad = [np.inf, np.nan, 0.0]
    assert np.isnan(parameter.value[0]) and np.isnan(parameter.grad[1])


# =============================================================================
# 2. Setters
# =============================================================================
@pytest.mark.parametrize("attribute", ["value", "grad"])
def test_setter_stores_a_read_only_float64_copy(attribute):
    parameter = weights()
    new = np.arange(6, dtype=np.int32).reshape(3, 2)
    setattr(parameter, attribute, new)
    stored = getattr(parameter, attribute)
    np.testing.assert_array_equal(stored, new)
    assert stored.dtype == np.float64 and not stored.flags.writeable and stored.flags.c_contiguous
    new[0, 0] = 99
    assert stored[0, 0] == 0.0


@pytest.mark.parametrize("attribute", ["value", "grad"])
def test_setter_copies_even_float64_arrays(attribute):
    parameter = weights()
    new = np.ones((3, 2))
    setattr(parameter, attribute, new)
    assert getattr(parameter, attribute) is not new and new.flags.writeable


@pytest.mark.parametrize("attribute", ["value", "grad"])
def test_setter_accepts_lists_and_fortran_arrays(attribute):
    parameter = weights()
    setattr(parameter, attribute, [[1, 2], [3, 4], [5, 6]])
    np.testing.assert_array_equal(getattr(parameter, attribute), [[1, 2], [3, 4], [5, 6]])
    setattr(parameter, attribute, np.asfortranarray(np.ones((3, 2))))
    assert getattr(parameter, attribute).flags.c_contiguous


@pytest.mark.parametrize("attribute", ["value", "grad"])
@pytest.mark.parametrize("bad_shape", [(2, 3), (3,), (2,), (6,), (1, 2), (3, 1), (1, 3, 2), (3, 2, 1), (), (5, 3, 2)],
                         ids=str)
def test_setter_requires_exactly_the_original_shape_even_if_broadcastable(attribute, bad_shape):
    parameter = weights()
    with pytest.raises(ValueError, match=f"weights.{attribute} must have shape \\(3, 2\\)"):
        setattr(parameter, attribute, np.zeros(bad_shape))


def test_bias_gradient_without_the_batch_sum_is_rejected():
    """The classic bug: dL/db = G (shape (N, out)) instead of G.sum(axis=0)."""
    bias = Parameter(np.zeros(4), "bias")
    batch_gradient = np.ones((8, 4))
    with pytest.raises(ValueError, match="bias.grad must have shape \\(4,\\), got \\(8, 4\\)"):
        bias.grad = batch_gradient
    bias.grad = batch_gradient.sum(axis=0)
    np.testing.assert_array_equal(bias.grad, np.full(4, 8.0))


def test_zero_dimensional_parameter_accepts_scalars_but_not_length_one_arrays():
    scale = Parameter(2.0, "scale")
    scale.value = 3
    scale.grad = np.float32(0.5)
    assert scale.value == 3.0 and scale.grad == 0.5
    with pytest.raises(ValueError, match="scale.value must have shape \\(\\)"):
        scale.value = [1.0]


@pytest.mark.parametrize("attribute", ["value", "grad"])
@pytest.mark.parametrize("bad", [[["a", "b"]] * 3, [[None, None]] * 3, np.ones((3, 2)) * 1j], ids=["str", "none", "complex"])
def test_setter_rejects_non_real_data_with_type_error(attribute, bad):
    with pytest.raises(TypeError, match=f"expected real numbers for weights.{attribute}"):
        setattr(weights(), attribute, bad)


@pytest.mark.parametrize("attribute", ["value", "grad"])
def test_a_failed_set_leaves_the_old_array_in_place(attribute):
    parameter = weights()
    setattr(parameter, attribute, np.full((3, 2), 7.0))
    before = getattr(parameter, attribute)
    for bad in (np.zeros((2, 3)), [["x", "y"]] * 3):
        with pytest.raises((ValueError, TypeError)):
            setattr(parameter, attribute, bad)
        assert getattr(parameter, attribute) is before


def test_grad_can_be_reset_to_none():
    parameter = weights()
    parameter.grad = np.ones((3, 2))
    parameter.grad = None
    assert parameter.grad is None


def test_value_cannot_be_set_to_none():
    with pytest.raises(TypeError):
        weights().value = None


def test_setting_value_keeps_grad_and_setting_grad_keeps_value():
    parameter = weights()
    parameter.grad = np.ones((3, 2))
    grad = parameter.grad
    parameter.value = np.zeros((3, 2))
    assert parameter.grad is grad
    value = parameter.value
    parameter.grad = np.full((3, 2), 2.0)
    assert parameter.value is value


def test_shape_never_changes():
    parameter = weights((4, 5))
    parameter.value = np.zeros((4, 5))
    parameter.grad = np.zeros((4, 5))
    assert parameter.shape == (4, 5)


# =============================================================================
# 3. Read-only storage
# =============================================================================
@pytest.mark.parametrize("operation", [
    lambda p: p.value.__setitem__((0, 0), 1.0),
    lambda p: p.value.__isub__(1.0),
    lambda p: p.grad.__imul__(2.0),
    lambda p: p.grad.__setitem__(slice(None), 0.0),
    lambda p: p.value.fill(0.0),
    lambda p: np.add(p.value, 1.0, out=p.value),
], ids=["setitem", "isub", "grad_imul", "grad_slice", "fill", "ufunc_out"])
def test_in_place_updates_raise(operation):
    parameter = weights()
    parameter.grad = np.ones((3, 2))
    before = parameter.value.copy(), parameter.grad.copy()
    with pytest.raises(ValueError, match="read-only"):
        operation(parameter)
    np.testing.assert_array_equal(parameter.value, before[0])
    np.testing.assert_array_equal(parameter.grad, before[1])


def test_augmented_assignment_on_the_property_raises_instead_of_updating_in_place():
    parameter = weights()
    with pytest.raises(ValueError, match="read-only"):
        parameter.value -= 0.1


def test_a_gradient_step_by_assignment_works():
    parameter = Parameter([[1.0, 2.0]], "w")
    parameter.grad = [[0.5, -1.0]]
    parameter.value = parameter.value - 0.1 * parameter.grad
    np.testing.assert_allclose(parameter.value, [[0.95, 2.1]], rtol=1e-15)


def test_reading_does_not_copy():
    parameter = weights()
    parameter.grad = np.ones((3, 2))
    assert parameter.value is parameter.value and parameter.grad is parameter.grad


def test_the_writeable_flag_cannot_be_turned_back_on_through_a_view():
    view = weights().value.view()
    with pytest.raises(ValueError):
        view.flags.writeable = True


# =============================================================================
# 4. Identity, hashing, repr, slots
# =============================================================================
def test_parameters_compare_and_hash_by_identity():
    first, second = Parameter([1.0, 2.0], "w"), Parameter([1.0, 2.0], "w")
    assert first == first and first != second
    state = {first: "velocity 1", second: "velocity 2"}
    assert state[first] == "velocity 1" and len(state) == 2
    first.value = [5.0, 6.0]
    assert state[first] == "velocity 1"   # the hash does not depend on the value


def test_name_and_shape_are_read_only():
    parameter = weights()
    with pytest.raises(AttributeError):
        parameter.name = "other"
    with pytest.raises(AttributeError):
        parameter.shape = (2, 3)


def test_unknown_attributes_cannot_be_created_by_typos():
    with pytest.raises(AttributeError):
        weights().gard = np.zeros((3, 2))


def test_repr_shows_name_shape_and_whether_a_gradient_is_set():
    parameter = weights((3, 2), name="dense_1.weights")
    assert repr(parameter) == "Parameter(name='dense_1.weights', shape=(3, 2), grad=None)"
    parameter.grad = np.zeros((3, 2))
    assert repr(parameter) == "Parameter(name='dense_1.weights', shape=(3, 2), grad=set)"


# =============================================================================
# Arrays handed over by the library
# =============================================================================
@pytest.mark.parametrize("take, attribute", [("_take_value", "value"), ("_take_grad", "grad")])
def test_take_stores_a_new_array_itself_and_makes_it_read_only(take, attribute):
    parameter = Parameter(np.zeros((2, 3)), "w")
    array = np.ones((2, 3))
    getattr(parameter, take)(array)
    assert getattr(parameter, attribute) is array and not array.flags.writeable


@pytest.mark.parametrize("take, attribute", [("_take_value", "value"), ("_take_grad", "grad")])
def test_take_copies_what_cannot_be_stored_and_checks_the_shape(take, attribute):
    columns, rows = np.arange(12.0).reshape(2, 6)[:, :3], np.arange(12.0).reshape(4, 3)[:2]
    for array in [columns, rows, np.asfortranarray(np.ones((2, 3))), np.ones((2, 3), dtype=np.float32)]:
        parameter = Parameter(np.zeros((2, 3)), "w")
        getattr(parameter, take)(array)
        stored = getattr(parameter, attribute)
        assert not np.shares_memory(stored, array) and array.flags.writeable
        assert stored.dtype == np.float64 and stored.flags.c_contiguous and not stored.flags.writeable
        np.testing.assert_array_equal(stored, array)
    with pytest.raises(ValueError, match="must have shape"):
        getattr(parameter, take)(np.ones(3))
