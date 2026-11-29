import functools as ft
import re
from typing import Literal

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.core
import jax.numpy as jnp
import pytest


def _f(x):
    x = eqx.error_if(x, x < 0, "x must be non-negative")
    return jax.nn.relu(x)


# Strangely, JAX raises different errors depending on context.
_error = pytest.raises((ValueError, RuntimeError), match="x must be non-negative")


def test_basic():
    jf = jax.jit(_f)
    _f(1.0)
    jf(1.0)
    with _error as exc:
        jf(-1.0)
    assert "Batch index" not in str(exc.value)


def test_vmap():
    vf = jax.vmap(_f)
    jvf = jax.jit(vf)
    good = jnp.array([1.0, 1.0])
    bad1 = jnp.array([1.0, -1.0])
    bad2 = jnp.array([-1.0, -1.0])

    vf(good)
    jvf(good)
    with pytest.raises(
        (ValueError, RuntimeError),
        match=re.escape("Batch index (1,) had error:\nx must be non-negative"),
    ) as exc:
        vf(bad1)
    assert "Batch index (0,)" not in str(exc.value)
    with pytest.raises(
        (ValueError, RuntimeError),
        match=re.escape(
            "Batch index (0,) had error:\nx must be non-negative\n\n"
            "Batch index (1,) had error:\nx must be non-negative"
        ),
    ):
        vf(bad2)
    with pytest.raises(
        (ValueError, RuntimeError),
        match=re.escape("Batch index (1,) had error:\nx must be non-negative"),
    ) as exc:
        jvf(bad1)
    assert "Batch index (0,)" not in str(exc.value)
    with pytest.raises(
        (ValueError, RuntimeError),
        match=re.escape(
            "Batch index (0,) had error:\nx must be non-negative\n\n"
            "Batch index (1,) had error:\nx must be non-negative"
        ),
    ):
        jvf(bad2)


def test_jvp():
    def g(p, t):
        return jax.jvp(_f, (p,), (t,))

    jg = jax.jit(g)

    for h in (g, jg):
        h(1.0, 1.0)
        h(1.0, -1.0)
        with _error:
            h(-1.0, 1.0)
        with _error:
            h(-1.0, -1.0)


def test_grad():
    g = jax.grad(_f)
    jg = jax.jit(g)

    for h in (g, jg):
        h(1.0)
        with _error:
            h(-1.0)


def test_grad2():
    @jax.jit
    @jax.grad
    def f(x, y, z):
        x = eqxi.nondifferentiable_backward(x)
        x, y = eqx.error_if((x, y), z, "oops")
        return y

    f(1.0, 1.0, True)


def test_tracetime():
    @jax.jit
    def f(x):
        return eqx.error_if(x, True, "hi")

    with pytest.raises((ValueError, RuntimeError), match="hi"):
        f(1.0)


def test_nan():
    @jax.jit
    def f(x, pred):
        return eqx.error_if(x, pred, "hi", on_error="nan")

    y = f(1.0, True)
    assert jnp.isnan(y)


def test_off_tracetime():
    @jax.jit
    def f(x):
        return eqx.error_if(x, True, "hi", on_error="off") + 1

    assert jnp.isclose(f(1.0), 2.0)


def test_off():
    @jax.jit
    def f(x, pred):
        return eqx.error_if(x, pred, "hi", on_error="off")

    assert jnp.isclose(f(1.0, True), 1.0)


def test_assert_dce():
    @jax.jit
    def f(x):
        x = x + 1
        eqxi.assert_dce(x, msg="oh no")
        return x

    f(1.0)

    @jax.jit
    def g(x):
        x = x + 1
        eqxi.assert_dce(x, msg="oh no")
        return x

    with jax.disable_jit():
        g(1.0)


def test_traceback_runtime_eqx(caplog):
    @eqx.filter_jit
    def f(x):
        return g(x)

    @eqx.filter_jit
    def g(x):
        return eqx.error_if(x, x > 0, "egads")

    try:
        f(jnp.array(1.0))
    except Exception as e:
        assert caplog.text == ""
        assert e.__cause__ is None
        msg = str(e).strip()
        assert msg.startswith("Above is the stack outside of JIT")
        assert "egads" in msg
        assert "EQX_ON_ERROR" in msg


def test_traceback_runtime_custom():
    class FooException(Exception):
        pass

    @eqx.filter_jit
    def f(x):
        return g(x)

    @eqx.filter_jit
    def g(x):
        def _raises():
            raise FooException("egads")

        return jax.pure_callback(_raises, x)  # pyright: ignore

    try:
        f(jnp.array(1.0))
    except Exception as e:
        assert "egads" in str(e)
        assert "EQX_ON_ERROR" not in str(e)


# https://github.com/patrick-kidger/equinox/issues/1156
def test_error_after_success():
    @eqx.filter_jit
    def foo(x):
        return eqx.error_if(x, x > 0.0, "foo")

    foo(jnp.array(-1.0))
    try:
        foo(jnp.array(1.0))
    except Exception as e:
        assert type(e) is eqx.EquinoxRuntimeError


def test_nan_dtypes_and_empty():
    @jax.jit
    def f(x, pred):
        return eqx.error_if(x, pred, "hi", on_error="nan")

    x = (
        jnp.array([1.0, 2.0], dtype=jnp.float32),
        jnp.array([1, 2], dtype=jnp.int32),
        jnp.array([False, True], dtype=jnp.bool_),
        jnp.zeros((0, 3), dtype=jnp.float32),
    )
    out_ok = f(x, jnp.array(False))
    assert jnp.allclose(out_ok[0], x[0])
    assert jnp.array_equal(out_ok[1], x[1])
    assert jnp.array_equal(out_ok[2], x[2])
    assert out_ok[3].shape == (0, 3)

    out_nan = f(x, jnp.array(True))
    assert jnp.all(jnp.isnan(out_nan[0]))
    assert jnp.all(out_nan[1] == jnp.iinfo(jnp.int32).max)
    assert jnp.all(out_nan[2])
    assert out_nan[3].shape == (0, 3)


def test_nan_grad_no_leak():
    def f(x, pred):
        return jnp.sum(eqx.error_if(x, pred, "hi", on_error="nan"))

    g = jax.jit(jax.grad(f))
    assert jnp.allclose(g(jnp.array([1.0, 2.0]), jnp.array(False)), jnp.ones(2))
    assert jnp.allclose(g(jnp.array([1.0, 2.0]), jnp.array(True)), jnp.ones(2))


def _make_boxed_types(quax):
    class Boxed(quax.ArrayValue):
        array: jax.Array = eqx.field(converter=jnp.asarray)

        def aval(self):
            return jax.core.ShapedArray(
                jnp.shape(self.array), jnp.result_type(self.array)
            )

        def materialise(self):
            return self.array

        @staticmethod
        def default(primitive, values, params):
            raw = [v.array if isinstance(v, Boxed) else v for v in values]
            out = primitive.bind(*raw, **params)
            box = (
                lambda a: Boxed(a)
                if eqx.is_array(a) and jnp.issubdtype(a.dtype, jnp.inexact)
                else a
            )
            return [box(a) for a in out] if primitive.multiple_results else box(out)

    class StrictBoxed(quax.ArrayValue):
        array: jax.Array = eqx.field(converter=jnp.asarray)

        def aval(self):
            return jax.core.ShapedArray(
                jnp.shape(self.array), jnp.result_type(self.array)
            )

        def materialise(self):
            raise RuntimeError("StrictBoxed declined to materialise")

        @staticmethod
        def default(primitive, values, params):
            raw = [v.array if isinstance(v, StrictBoxed) else v for v in values]
            out = primitive.bind(*raw, **params)
            box = lambda a: StrictBoxed(a) if eqx.is_array(a) else a
            return [box(a) for a in out] if primitive.multiple_results else box(out)

    return Boxed, StrictBoxed


_OnError = Literal["raise", "nan", "off"]
_MODES: tuple[_OnError, ...] = ("raise", "nan", "off")


def test_quax_preserves_wrapper():
    quax = pytest.importorskip("quax")
    Boxed, StrictBoxed = _make_boxed_types(quax)

    for cls in (Boxed, StrictBoxed):
        for mode in _MODES:
            for wrap_jit in (False, True):

                def f(v, m: _OnError = mode):
                    return eqxi.error_if(v, v[0] > 100.0, "never fires", on_error=m)

                fn = quax.quaxify(f)
                if wrap_jit:
                    fn = jax.jit(fn)
                out = fn(cls(jnp.array([1.0, 2.0])))
                assert type(out) is cls
                assert jnp.allclose(out.array, jnp.array([1.0, 2.0]))

    # Empty shape must also preserve wrapper (lax.select does not short-circuit).
    for mode in _MODES:
        out_empty = jax.jit(
            quax.quaxify(
                ft.partial(
                    eqxi.error_if,
                    pred=jnp.array(False),
                    msg="never fires",
                    on_error=mode,
                )
            )
        )(StrictBoxed(jnp.zeros((0, 3))))
        assert type(out_empty) is StrictBoxed
        assert out_empty.shape == (0, 3)

    # Breakpoint branch under jit.
    out_bp = jax.jit(
        quax.quaxify(
            lambda v: eqxi.error_if(
                v, v[0] > 100.0, "never fires", on_error="breakpoint"
            )
        )
    )(StrictBoxed(jnp.array([1.0, 2.0])))
    assert type(out_bp) is StrictBoxed
    assert jnp.allclose(out_bp.array, jnp.array([1.0, 2.0]))


def test_quax_pytree_and_runtime_triggers():
    quax = pytest.importorskip("quax")
    _, StrictBoxed = _make_boxed_types(quax)

    x_tree = {
        "f32": StrictBoxed(jnp.array([1.0, 2.0])),
        "empty": StrictBoxed(jnp.zeros((0, 3))),
        "i32": StrictBoxed(jnp.array([7, 8], dtype=jnp.int32)),
        "bool": StrictBoxed(jnp.array([False, True])),
        "plain": jnp.array([3.0, 4.0]),
        "static": ("meta", None),
    }
    for mode in _MODES:
        out = eqx.filter_jit(
            quax.quaxify(ft.partial(eqxi.error_if, msg="boom", on_error=mode))
        )(x_tree, jnp.array(False))
        assert type(out["f32"]) is StrictBoxed
        assert type(out["empty"]) is StrictBoxed and out["empty"].shape == (0, 3)
        assert type(out["i32"]) is StrictBoxed
        assert type(out["bool"]) is StrictBoxed
        assert out["static"] == ("meta", None)

    out_nan = eqx.filter_jit(
        quax.quaxify(lambda t: eqxi.error_if(t, True, "nan", on_error="nan"))
    )(x_tree)
    assert type(out_nan["f32"]) is StrictBoxed and jnp.all(
        jnp.isnan(out_nan["f32"].array)
    )
    assert type(out_nan["empty"]) is StrictBoxed and out_nan["empty"].shape == (0, 3)
    assert type(out_nan["i32"]) is StrictBoxed and jnp.all(
        out_nan["i32"].array == jnp.iinfo(jnp.int32).max
    )
    assert type(out_nan["bool"]) is StrictBoxed and jnp.all(out_nan["bool"].array)

    if jax.default_backend() != "tpu":
        with pytest.raises((ValueError, RuntimeError), match="neg error"):
            quax.quaxify(
                eqx.filter_jit(lambda v: eqxi.error_if(v, v[0] < 0, "neg error"))
            )(StrictBoxed(jnp.array([-1.0, 2.0])))


def test_quax_transforms():
    quax = pytest.importorskip("quax")
    Boxed, StrictBoxed = _make_boxed_types(quax)

    def loss(x, pred, mode: _OnError):
        y = eqxi.error_if(x, pred, "boom", on_error=mode)
        return jnp.sum(y * 2.0)

    for mode in _MODES:
        g = jax.jit(
            jax.grad(
                lambda arr: quax.quaxify(loss)(Boxed(arr), jnp.array(False), mode).array
            )
        )(jnp.array([1.0, 2.0]))
        assert jnp.allclose(g, jnp.array([2.0, 2.0]))

        fg = eqx.filter_jit(
            eqx.filter_grad(
                lambda bx: quax.quaxify(loss)(bx, jnp.array(False), mode).array
            )
        )(Boxed(jnp.array([1.0, 2.0])))
        assert type(fg) is Boxed and jnp.allclose(fg.array, jnp.array([2.0, 2.0]))

        def check_fn(z, m: _OnError = mode):
            return eqxi.error_if(z, z[0] < 0, "boom", on_error=m)

        p_out, t_out = quax.quaxify(lambda p, t: jax.jvp(check_fn, (p,), (t,)))(
            Boxed(jnp.array([1.0, 2.0])), Boxed(jnp.array([3.0, 4.0]))
        )
        assert type(p_out) is Boxed and type(t_out) is Boxed
        assert jnp.allclose(p_out.array, jnp.array([1.0, 2.0]))
        assert jnp.allclose(t_out.array, jnp.array([3.0, 4.0]))

        vf1 = jax.jit(jax.vmap(quax.quaxify(check_fn)))(
            StrictBoxed(jnp.array([[1.0, 2.0], [3.0, 4.0]]))
        )
        vf2 = jax.jit(quax.quaxify(jax.vmap(check_fn)))(
            StrictBoxed(jnp.array([[1.0, 2.0], [3.0, 4.0]]))
        )
        assert type(vf1) is StrictBoxed and type(vf2) is StrictBoxed

    g_nan = jax.jit(
        jax.grad(
            lambda arr: quax.quaxify(loss)(Boxed(arr), jnp.array(True), "nan").array
        )
    )(jnp.array([1.0, 2.0]))
    assert jnp.allclose(g_nan, jnp.array([2.0, 2.0]))

    @jax.jit
    @jax.grad
    def f_nd(x_arr, y_arr, z):
        bx = Boxed(eqxi.nondifferentiable_backward(x_arr))
        by = Boxed(y_arr)
        bx, by = quax.quaxify(
            lambda pair: eqxi.error_if(pair, z, "oops", on_error="nan")
        )((bx, by))
        return jnp.sum(by.array)

    assert jnp.allclose(f_nd(jnp.array(1.0), jnp.array(3.0), True), 0.0)
