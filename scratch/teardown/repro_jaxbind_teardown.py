"""Minimal standalone reproducer for jaxbind SIGABRT during Python shutdown.

Cause:
    `jaxbind` lowers `_prim` to `jax.ffi.ffi_call("cpu_pycall", ...)` without
    `has_side_effect=True` and declares no effects on `_prim`. JAX therefore
    executes the FFI call without runtime tokens, so `dispatch.wait_for_tokens`
    during `atexit` does not wait for queued callbacks on `tf_XLAExecute`.

    Once `Py_FinalizeEx` sets `_PyRuntime.finalizing`, an XLA worker thread
    entering `_jaxbind::pycallImpl` (`nb::gil_scoped_acquire` ->
    `PyGILState_Ensure` -> `take_gil`) hits CPython's finalization check and
    calls `PyThread_exit_thread` -> `pthread_exit`. On Linux/glibc,
    `pthread_exit` unwinds via `_Unwind_ForcedUnwind`, which hits a `noexcept`
    frame in `libjax_common.so` / `_jaxbind.so`, causing `libstdc++` to invoke
    `std::terminate()` with no active exception:

        terminate called without an active exception   (SIGABRT, rc=-6)

Fix (upstream in `jaxbind/jaxbind.py`):
    Declare `{jax._src.ffi._FfiEffect}` in `_prim.def_effectful_abstract_eval`
    and pass `has_side_effect=True` to `jax.ffi.ffi_call(...)`, so JAX attaches
    a runtime token and drains all queued FFI calls during `atexit` before
    `Py_FinalizeEx` begins finalizing the interpreter.

Usage:
    python scratch/teardown/repro_jaxbind_teardown.py          # aborts (rc=-6)
    python scratch/teardown/repro_jaxbind_teardown.py --fix    # exits 0
"""

from __future__ import annotations

import argparse
from functools import partial
import pickle

import jax
import jax.numpy as jnp
from jaxbind import get_linear_call
import numpy as np


def _callback(out, args, kwargs_dump):
    out[0][:] = args[0]


def _abstract(x):
    return ((x.shape, x.dtype),)


def _apply_fix() -> None:
    from jax._src import ffi as jax_ffi
    from jax.interpreters import mlir
    import jaxbind.jaxbind as jb

    def _exec_abstract_eff(*args, _func, **kwargs):
        return jb._exec_abstract(*args, _func=_func, **kwargs), {jax_ffi._FfiEffect}

    def _ffi_func_se(*args, _func, _platform="cpu", **kwargs):
        out_type = jb._exec_abstract(*args, _func=_func, **kwargs)
        kwargs_serial = np.frombuffer(pickle.dumps(kwargs), dtype=np.uint8)
        return jax.ffi.ffi_call(_platform + "_pycall", out_type, has_side_effect=True)(
            kwargs_serial, *args, id_func=id(_func.f)
        )

    jb._prim.def_effectful_abstract_eval(_exec_abstract_eff)
    lowering = mlir.lower_fun(_ffi_func_se, multiple_results=True)
    for platform in ("cpu", "gpu"):
        mlir.register_lowering(jb._prim, partial(lowering, _platform=platform), platform=platform)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fix", action="store_true")
    args = p.parse_args()
    if args.fix:
        _apply_fix()

    prim = get_linear_call(_callback, _callback, _abstract, _abstract)
    a = jnp.ones((3000, 3000), dtype=jnp.float32)
    # Warm up compilation so the final dispatch is pure async execution.
    prim((a @ a)[0, :100])[0].block_until_ready()

    # Queue slow XLA work followed by a jaxbind FFI callback, then exit without blocking.
    z = ((a @ a) @ a) @ a
    _y = prim(z[0, :100])[0]


if __name__ == "__main__":
    main()
