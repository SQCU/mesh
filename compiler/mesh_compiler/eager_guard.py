# SPDX-License-Identifier: Apache-2.0
"""Runtime interlock preventing eager PyTorch native execution once `mesh_compiler` is imported.

PyTorch is used here strictly as a source DSL for defining models and lowering them
AOT into `libmesh-graph` (`meshlib`) compiled functions. Running native PyTorch
execution kernels (especially on Apple Silicon MPS or eager CPU compute kernels)
bypasses `mesh_compiler`'s static workspace planner and compressed tensor codecs,
and can cause unbounded unified-memory allocator growth.

Once `mesh_compiler` is imported, `EagerPyTorchGuardMode` is armed globally:
  - Transparently allows:
      * `meta` / `FakeTensor` / FX `Proxy` tracing (model definition & lowering)
      * `torch.ops.mesh.*` lowered `meshlib` ops
      * `torch.ops.vllm_sasser.*` compiled SM120 literal-SASS / CUDA cubin ops
      * CPU buffer/metadata/staging ops required to feed `libmesh-graph` C-API buffers
      * Explicitly scoped compiler-frontend packing via `allow_compiler_frontend(...)`
  - Blocks:
      * ANY op executing on `mps` or `cuda` tensors (including `.to("mps")`)
      * ANY eager compute kernel (`mm`, `bmm`, `addmm`, `matmul`, `linear`,
        `convolution`, `scaled_dot_product_attention`, `softmax`, `layer_norm`,
        `rms_norm`, `silu`, `gelu`, `embedding`, `cross_entropy`, etc.) on real tensors
  - When triggered:
      * Non-interactive runtimes: raises `EagerPyTorchForbiddenError` immediately.
      * Interactive TTY: emits a detailed warning and requires the operator to type
        the exact assent phrase letter-by-letter in raw mode (rejecting paste bursts).
"""

from __future__ import annotations

import builtins
from contextlib import contextmanager
import os
import select
import sys
import sysconfig
import termios
import threading
import traceback
import tty
from typing import Any, Callable, Iterator

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ASSENT_PHRASE = "I ASSENT TO EAGER PYTORCH"

# Eager compute ops blocked on real non-meta tensors (even on CPU) once mesh_compiler is imported.
_BLOCKED_COMPUTE_OPS: frozenset[str] = frozenset({
    "aten.mm",
    "aten.bmm",
    "aten.addmm",
    "aten.baddbmm",
    "aten.matmul",
    "aten.mv",
    "aten.linear",
    "aten._scaled_mm",
    "aten.convolution",
    "aten._convolution",
    "aten.conv1d",
    "aten.conv2d",
    "aten.scaled_dot_product_attention",
    "aten._scaled_dot_product_flash_attention",
    "aten._scaled_dot_product_efficient_attention",
    "aten._scaled_dot_product_math",
    "aten._softmax",
    "aten.softmax",
    "aten._log_softmax",
    "aten.log_softmax",
    "aten.argmax",
    "aten.multinomial",
    "aten.native_layer_norm",
    "aten.layer_norm",
    "aten.rms_norm",
    "aten.native_group_norm",
    "aten.silu",
    "aten.gelu",
    "aten.embedding",
    "aten.cross_entropy_loss",
    "aten.nll_loss_forward",
    "aten.nll_loss_backward",
    "aten._softmax_backward_data",
    "aten._log_softmax_backward_data",
    "aten.native_layer_norm_backward",
    "aten.convolution_backward",
    "aten.embedding_dense_backward",
})

_BLOCKED_ACCELERATOR_DEVICES: frozenset[str] = frozenset({"mps", "cuda"})

_GUARD_LOCK = threading.RLock()
_GUARD_INSTALLED = False
_GUARD_MODE: EagerPyTorchGuardMode | None = None
_NUMPY_GUARD_INSTALLED = False
_ORIG_BUILTIN_IMPORT: Callable[..., Any] | None = None
_NPZ_PATCHED = False
_SESSION_ASSENTED = False
_FRONTEND_LOCAL = threading.local()

_STDLIB_PREFIXES: tuple[str, ...] = tuple(
    p
    for p in (
        sysconfig.get_path("stdlib"),
        sysconfig.get_path("platstdlib"),
        sysconfig.get_path("purelib"),
        sysconfig.get_path("platlib"),
    )
    if p
)
_MESH_COMPILER_DIR = os.path.dirname(os.path.abspath(__file__))


class EagerPyTorchForbiddenError(RuntimeError):
    """Raised when eager PyTorch native execution is attempted after importing `mesh_compiler`."""


class NumpyTensorNamespaceForbiddenError(RuntimeError):
    """Raised when `numpy` or `.npz` I/O is used in a tensor namespace under `mesh_compiler`."""


def _frontend_depth() -> int:
    return int(getattr(_FRONTEND_LOCAL, "depth", 0))


@contextmanager
def allow_compiler_frontend(reason: str = "compiler_frontend") -> Iterator[None]:
    """Explicit internal scope for AOT compiler-frontend host utilities (e.g. codec packing/tests).

    Never use this to wrap model forward/backward execution; it is strictly for
    AOT weight-packing, codec calibration, and lowering utilities inside `mesh_compiler`.
    """
    _ = reason
    prev = _frontend_depth()
    _FRONTEND_LOCAL.depth = prev + 1
    try:
        yield
    finally:
        _FRONTEND_LOCAL.depth = prev


def _iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _iter_tensors(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _iter_tensors(x)


def _is_symbolic_tensor(t: torch.Tensor) -> bool:
    if t.device.type == "meta":
        return True
    # FakeTensor (torch._subclasses.fake_tensor) or FX Proxy subclasses
    cls_name = type(t).__name__
    if "FakeTensor" in cls_name or "Proxy" in cls_name:
        return True
    return False


def _op_base_name(func: Any) -> str:
    name = getattr(func, "_name", None) or str(func)
    # Strip overload suffix e.g. 'aten::mm.default' or 'aten.mm.default' -> 'aten.mm'
    name = name.replace("::", ".")
    parts = name.split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return name


def _format_caller_summary() -> str:
    stack = traceback.extract_stack()
    for frame in reversed(stack):
        fn = frame.filename
        if "eager_guard.py" in fn or "/torch/" in fn or "\\torch\\" in fn:
            continue
        return f"{fn}:{frame.lineno} in {frame.name}"
    return "<unknown>"


def request_letter_by_letter_assent(
    warning_text: str,
    *,
    phrase: str = ASSENT_PHRASE,
    char_reader: Callable[[], tuple[str, bool]] | None = None,
    stream: Any = None,
) -> bool:
    """Require interactive letter-by-letter operator assent in raw TTY mode.

    Args:
        warning_text: Detailed diagnostic printed before the assent prompt.
        phrase: Exact phrase that must be typed character-by-character.
        char_reader: Optional test hook returning `(ch, has_buffered_burst)`.
        stream: Output stream (defaults to `sys.stderr`).
    """
    out = stream if stream is not None else sys.stderr
    out.write("\n" + "=" * 78 + "\n")
    out.write(warning_text + "\n")
    out.write("=" * 78 + "\n")
    out.flush()

    if char_reader is None:
        if not (sys.stdin.isatty() and out.isatty()):
            return False

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            out.write(
                f"Type the exact phrase letter-by-letter to allow eager PyTorch execution "
                f"(paste rejected; Ctrl-C to abort):\r\n  Target: {phrase}\r\n  Input : "
            )
            out.flush()
            idx = 0
            while idx < len(phrase):
                ch_b = os.read(fd, 1)
                if not ch_b:
                    return False
                ch = ch_b.decode("utf-8", errors="ignore")
                if ch in ("\x03", "\x04", "\x1b"):  # Ctrl-C / Ctrl-D / Esc
                    out.write("\r\n[mesh_compiler] Aborted by operator.\r\n")
                    out.flush()
                    return False
                # Reject paste bursts: if more bytes are immediately queued right behind this char
                rlist, _, _ = select.select([fd], [], [], 0.0)
                if rlist:
                    # Drain pasted burst and reset
                    while select.select([fd], [], [], 0.0)[0]:
                        os.read(fd, 256)
                    idx = 0
                    out.write("\r\n[mesh_compiler] Paste burst detected and rejected — type ONE letter at a time.\r\n  Input : ")
                    out.flush()
                    continue
                if ch == phrase[idx]:
                    out.write(ch)
                    out.flush()
                    idx += 1
                else:
                    idx = 0
                    out.write("\r\n[mesh_compiler] Mismatch — restart from letter 1.\r\n  Input : ")
                    out.flush()
            out.write("\r\n[mesh_compiler] Interactive letter-by-letter assent recorded for this process.\r\n")
            out.flush()
            return True
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    # Testable hook path (same state machine: rejects bursts, requires exact letter-by-letter sequence)
    idx = 0
    while idx < len(phrase):
        ch, has_burst = char_reader()
        if not ch or ch in ("\x03", "\x04", "\x1b"):
            return False
        if has_burst:
            idx = 0
            continue
        if ch == phrase[idx]:
            idx += 1
        else:
            idx = 0
    return True


class EagerPyTorchGuardMode(TorchDispatchMode):
    """Global dispatch mode intercepting eager native PyTorch compute/accelerator ops."""

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        global _SESSION_ASSENTED
        kw = kwargs or {}

        # Fast-path bypasses: already assented, inside explicit compiler-frontend scope, or meshlib op.
        if _SESSION_ASSENTED or _frontend_depth() > 0:
            return func(*args, **kw)

        op_name = _op_base_name(func)
        if op_name.startswith("mesh.") or op_name.startswith("vllm_sasser."):
            return func(*args, **kw)

        tensors = list(_iter_tensors(args)) + list(_iter_tensors(kw))
        if tensors and all(_is_symbolic_tensor(t) for t in tensors):
            return func(*args, **kw)

        # Check explicit target device kwarg (e.g. `.to(device='mps')` or `torch.empty(..., device='mps')`)
        target_dev = kw.get("device")
        target_dev_type = ""
        if isinstance(target_dev, torch.device):
            target_dev_type = target_dev.type
        elif isinstance(target_dev, str):
            target_dev_type = target_dev.split(":")[0].lower()

        accel_devices = sorted(
            {t.device.type for t in tensors if not _is_symbolic_tensor(t) and t.device.type in _BLOCKED_ACCELERATOR_DEVICES}
            | ({target_dev_type} if target_dev_type in _BLOCKED_ACCELERATOR_DEVICES else set())
        )
        is_blocked_compute = op_name in _BLOCKED_COMPUTE_OPS

        if not accel_devices and not is_blocked_compute:
            return func(*args, **kw)

        # Violation detected! Build diagnostic warning and require letter-by-letter interactive assent.
        shapes = [f"{tuple(t.shape)}@{t.device.type}:{str(t.dtype).replace('torch.', '')}" for t in tensors[:4]]
        caller = _format_caller_summary()
        reason = (
            f"accelerator device(s) {accel_devices}"
            if accel_devices
            else f"eager compute op `{op_name}` on real tensor(s)"
        )
        warning_text = (
            "[mesh_compiler EAGER-PYTORCH INTERLOCK WARNING]\n"
            f"Attempted to execute native eager PyTorch op `{op_name}` ({reason}).\n"
            f"  Tensors: {shapes}\n"
            f"  Caller : {caller}\n"
            "Once `mesh_compiler` is imported, PyTorch is strictly a source DSL for lowering\n"
            "into `libmesh-graph` (`meshlib`) compiled functions — NEVER an Apple Silicon\n"
            "execution runtime. Lower this graph via `mesh_compiler` instead."
        )

        with _GUARD_LOCK:
            if not _SESSION_ASSENTED:
                assented = request_letter_by_letter_assent(warning_text)
                if not assented:
                    raise EagerPyTorchForbiddenError(
                        f"{warning_text}\n"
                        f"Blocked: interactive letter-by-letter assent ('{ASSENT_PHRASE}') was not granted."
                    )
                _SESSION_ASSENTED = True

        return func(*args, **kw)


def _is_exempt_library_path(filename: str | None) -> bool:
    """Allow internal Python stdlib, third-party site-packages (torch/transformers), and mesh_compiler internals."""
    if not filename:
        return False
    if filename.startswith("<frozen ") or filename == "<frozen importlib._bootstrap>":
        return True
    if "site-packages" in filename or "dist-packages" in filename:
        return True
    abs_f = os.path.abspath(filename) if not filename.startswith("<") else filename
    if abs_f.startswith(_MESH_COMPILER_DIR + os.sep):
        return True
    for pref in _STDLIB_PREFIXES:
        if abs_f.startswith(pref + os.sep):
            return True
    return False


def _namespace_has_tensors(ns: dict[str, Any] | None) -> bool:
    if not ns:
        return False
    for k, v in ns.items():
        if k in ("torch", "mesh_compiler", "safetensors", "Tensor"):
            return True
        if isinstance(v, torch.Tensor):
            return True
        mod_name = getattr(v, "__name__", "")
        if isinstance(mod_name, str) and mod_name.split(".")[0] in ("torch", "mesh_compiler", "safetensors"):
            return True
    return False


def _namespace_has_numpy(ns: dict[str, Any] | None) -> bool:
    if not ns:
        return False
    for k, v in ns.items():
        if k in ("numpy", "np") and getattr(v, "__name__", "").split(".")[0] == "numpy":
            return True
        mod_name = getattr(v, "__name__", "")
        if isinstance(mod_name, str) and mod_name.split(".")[0] == "numpy":
            return True
        mod_of_type = getattr(type(v), "__module__", "")
        if isinstance(mod_of_type, str) and mod_of_type.split(".")[0] == "numpy":
            return True
    return False


def assert_no_numpy_in_tensor_namespace(ns: dict[str, Any], *, caller: str = "<namespace>") -> None:
    """Fault if both `numpy` and tensors/torch/mesh_compiler coexist in `ns`."""
    if _namespace_has_numpy(ns) and _namespace_has_tensors(ns):
        raise NumpyTensorNamespaceForbiddenError(
            f"[mesh_compiler NPZ/NUMPY GUARD] Forbidden coexistence of `numpy` and tensors in {caller}. "
            "Do not import numpy or convert tensors to numpy arrays in any tensor namespace; "
            "write operations in PyTorch source DSL and compile via `mesh_compiler`."
        )


def _patch_numpy_npz_faults(np_mod: Any) -> None:
    """Wrap `numpy.savez`, `numpy.savez_compressed`, and `numpy.load` to fault in user namespaces."""
    global _NPZ_PATCHED
    if _NPZ_PATCHED:
        return
    for fn_name in ("savez", "savez_compressed", "load"):
        orig_fn = getattr(np_mod, fn_name, None)
        if orig_fn is None or getattr(orig_fn, "_mesh_npz_guarded", False):
            continue

        def _make_wrapper(orig: Any, label: str) -> Any:
            def _guarded(*args: Any, **kwargs: Any) -> Any:
                if _frontend_depth() > 0:
                    return orig(*args, **kwargs)
                caller_file = ""
                try:
                    fr = sys._getframe(1)
                    caller_file = str(fr.f_code.co_filename)
                except Exception:
                    caller_file = ""
                if not _is_exempt_library_path(caller_file):
                    raise NumpyTensorNamespaceForbiddenError(
                        f"[mesh_compiler NPZ/NUMPY GUARD] Forbidden `numpy.{label}(...)` call from {caller_file or '<unknown>'}. "
                        "`.npz` / `numpy.load` serialization is prohibited under meshlib."
                    )
                return orig(*args, **kwargs)

            _guarded._mesh_npz_guarded = True  # type: ignore[attr-defined]
            return _guarded

        setattr(np_mod, fn_name, _make_wrapper(orig_fn, fn_name))
    _NPZ_PATCHED = True


def _guarded_builtin_import(
    name: str,
    globals: dict[str, Any] | None = None,
    locals: Any = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    assert _ORIG_BUILTIN_IMPORT is not None
    top = name.split(".")[0] if level == 0 else ""

    if _frontend_depth() == 0 and top in ("numpy", "torch", "mesh_compiler", "safetensors"):
        caller_file = str(globals.get("__file__", "")) if isinstance(globals, dict) else ""
        if not caller_file:
            try:
                caller_file = str(sys._getframe(1).f_code.co_filename)
            except Exception:
                caller_file = ""
        if not _is_exempt_library_path(caller_file):
            if top == "numpy":
                in_restricted_repo = (
                    ("mesh" in caller_file)
                    or ("metal-microbench" in caller_file)
                    or ("sillytavern-fork" in caller_file)
                    or caller_file in ("", "<string>", "<stdin>", "<module>")
                    or caller_file.startswith("/tmp/")
                    or caller_file.startswith("/private/tmp/")
                )
                if in_restricted_repo or _namespace_has_tensors(globals):
                    raise NumpyTensorNamespaceForbiddenError(
                        f"[mesh/metal-microbench NO-NUMPY GUARD] Forbidden `import {name}` ({caller_file or '<interactive>'}). "
                        "numpy is prohibited across all `mesh` and `metal-microbench` namespaces; "
                        "use DLPack (`__dlpack__`) or native C/Metal/RDMA instead."
                    )
            elif top in ("torch", "mesh_compiler", "safetensors"):
                if _namespace_has_numpy(globals):
                    raise NumpyTensorNamespaceForbiddenError(
                        f"[mesh_compiler NPZ/NUMPY GUARD] Forbidden `import {name}` in a namespace that already imports `numpy` "
                        f"({caller_file or '<interactive>'}). Remove `numpy` from all tensor namespaces."
                    )

    mod = _ORIG_BUILTIN_IMPORT(name, globals, locals, fromlist, level)
    if top == "numpy" and not _NPZ_PATCHED and "numpy" in sys.modules:
        _patch_numpy_npz_faults(sys.modules["numpy"])
    return mod


def install_numpy_tensor_guard() -> bool:
    """Arm the runtime no-numpy & npz faulting guard (idempotent)."""
    global _NUMPY_GUARD_INSTALLED, _ORIG_BUILTIN_IMPORT
    from .no_numpy_guard import install_no_numpy_guard

    install_no_numpy_guard()
    with _GUARD_LOCK:
        if _NUMPY_GUARD_INSTALLED:
            return False
        _ORIG_BUILTIN_IMPORT = builtins.__import__
        builtins.__import__ = _guarded_builtin_import
        if "numpy" in sys.modules:
            _patch_numpy_npz_faults(sys.modules["numpy"])
        _NUMPY_GUARD_INSTALLED = True
        return True


_THREAD_GUARD_LOCAL = threading.local()


def install_eager_pytorch_guard() -> bool:
    """Arm the global EagerPyTorchGuardMode (idempotent; called automatically on `import mesh_compiler`)."""
    global _GUARD_INSTALLED, _GUARD_MODE
    with _GUARD_LOCK:
        if _GUARD_INSTALLED:
            ensure_thread_eager_guard()
            return False
        mode = EagerPyTorchGuardMode()
        mode.__enter__()
        _GUARD_MODE = mode
        _THREAD_GUARD_LOCAL.armed = True
        _THREAD_GUARD_LOCAL.mode = mode
        _GUARD_INSTALLED = True
        return True


def ensure_thread_eager_guard() -> bool:
    """Arm `EagerPyTorchGuardMode` on the current thread (TorchDispatchMode is thread-local)."""
    if getattr(_THREAD_GUARD_LOCAL, "armed", False):
        return False
    mode = EagerPyTorchGuardMode()
    mode.__enter__()
    _THREAD_GUARD_LOCAL.armed = True
    _THREAD_GUARD_LOCAL.mode = mode
    return True


def eager_guard_status() -> dict[str, Any]:
    return {
        "installed": _GUARD_INSTALLED,
        "numpy_guard_installed": _NUMPY_GUARD_INSTALLED,
        "session_assented": _SESSION_ASSENTED,
        "frontend_scope_depth": _frontend_depth(),
        "assent_phrase": ASSENT_PHRASE,
    }


def _reset_assent_for_testing() -> None:
    global _SESSION_ASSENTED
    with _GUARD_LOCK:
        _SESSION_ASSENTED = False
