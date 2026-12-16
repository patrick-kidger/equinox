from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest


hijax = pytest.importorskip("jax.experimental.hijax")  # JAX >= 0.8.2
# Renamed in JAX 0.12.
_HiPrim = getattr(hijax, "HiPrim", None) or hijax.VJPHiPrimitive


# A minimal hijax type: `Box` wraps one array. It is deliberately not a pytree, as a
# hijax value must be a leaf. `wrap` and `unwrap` are the primitives that move between
# `Box` and plain arrays.


@dataclass(frozen=True)
class Box:
    array: Any


@dataclass(frozen=True)
class BoxTy(hijax.HiType):
    shape: tuple[int, ...]
    dtype: Any

    def lo_ty(self):
        return [hijax.ShapedArray(self.shape, self.dtype)]

    def lower_val(self, value):
        return [value.array]

    def raise_val(self, array):
        return Box(array)

    def to_tangent_aval(self):
        return self

    def vspace_zero(self):
        return Box(jnp.zeros(self.shape, self.dtype))

    def vspace_add(self, x, y):
        return Box(x.array + y.array)


hijax.register_hitype(Box, lambda b: BoxTy(b.array.shape, b.array.dtype))


class _Wrap(_HiPrim):
    def __init__(self, aval):
        self.in_avals = (aval,)
        self.out_aval = BoxTy(aval.shape, aval.dtype)
        self.params = {}
        super().__init__()

    def expand(self, x):
        return Box(x)

    def vjp_fwd(self, nzs_in, x):
        return self(x), None

    def vjp_bwd_retval(self, res, g):
        return (unwrap(hijax.instantiate_zeros(g)),)


class _Unwrap(_HiPrim):
    def __init__(self, aval):
        self.in_avals = (aval,)
        self.out_aval = hijax.ShapedArray(aval.shape, aval.dtype)
        self.params = {}
        super().__init__()

    def expand(self, box):
        return box.array

    def vjp_fwd(self, nzs_in, box):
        return self(box), None

    def vjp_bwd_retval(self, res, g):
        return (wrap(hijax.instantiate_zeros(g)),)


def wrap(x):
    return _Wrap(jax.typeof(x))(x)


def unwrap(box):
    return _Unwrap(jax.typeof(box))(box)


def _loss(box):
    return jnp.sum(unwrap(box) ** 2)


def test_is_array():
    box = wrap(jnp.arange(3.0))
    assert eqx.is_array(box)
    assert eqx.is_inexact_array(box)
    assert not eqx.is_array([box])  # A container is not itself a hijax value.

    def f(box):  # Tracers of hijax values are not `jax.Array`s.
        assert eqx.is_array(box)
        assert eqx.is_inexact_array(box)
        return unwrap(box)

    jax.jit(f)(box)


class _BadStr:
    def __str__(self):
        raise RuntimeError


@pytest.mark.parametrize("x", [2**31, 2**100, "hi", b"hi", None, len, _BadStr()])
def test_is_array_other_leaves(x):
    # `jax.typeof` raises on all of these, or cannot represent them.
    assert not eqx.is_array(x)
    assert not eqx.is_inexact_array(x)


def test_partition():
    box = wrap(jnp.arange(3.0))
    dynamic, static = eqx.partition({"box": box, "other": "hi"}, eqx.is_array)
    assert dynamic == {"box": box, "other": None}
    assert static == {"box": None, "other": "hi"}


def test_filter_grad():
    box = wrap(jnp.arange(3.0))
    grad = eqx.filter_grad(_loss)(box)
    assert isinstance(grad, Box)
    assert np.array_equal(grad.array, 2 * np.arange(3.0))


def test_filter_grad_in_pytree():
    tree = {"box": wrap(jnp.arange(3.0)), "array": jnp.ones(2), "other": "hi"}

    def loss(tree):
        assert tree["other"] == "hi"
        return _loss(tree["box"]) + jnp.sum(tree["array"])

    grad = eqx.filter_grad(loss)(tree)
    assert np.array_equal(grad["box"].array, 2 * np.arange(3.0))
    assert np.array_equal(grad["array"], np.ones(2))
    assert grad["other"] is None


def test_filter_jit():
    trace_count = 0

    @eqx.filter_jit
    def f(box, seed):
        nonlocal trace_count
        trace_count += 1
        assert eqx.is_array(box)
        return unwrap(box) + seed % 7  # `seed` is static, and does not fit in int32.

    assert np.array_equal(f(wrap(jnp.arange(3.0)), 2**40), np.arange(3.0) + 2)
    assert np.array_equal(f(wrap(jnp.arange(3.0) + 1), 2**40), np.arange(3.0) + 3)
    assert trace_count == 1
