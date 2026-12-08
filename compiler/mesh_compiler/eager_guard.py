# SPDX-License-Identifier: Apache-2.0
"""Runtime interlock preventing eager PyTorch native execution once `mesh_compiler` is imported."""

from __future__ import annotations

from contextlib import contextmanager
import os
import select
import sys
import termios
import threading
import traceback
import tty
from typing import Any, Callable, Iterator

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .no_numpy_guard import _is_exempt_third_party, install_no_numpy_guard

ASSENT_PHRASE = "I ASSENT TO EAGER PYTORCH"

_BLOCKED_COMPUTE_OPS: frozenset[str] = frozenset({
    "aten.mm", "aten.bmm", "aten.addmm", "aten.baddbmm", "aten.matmul", "aten.mv", "aten.linear",
    "aten._scaled_mm", "aten.convolution", "aten._convolution", "aten.conv1d", "aten.conv2d",
    "aten.scaled_dot_product_attention", "aten._scaled_dot_product_flash_attention",
    "aten._scaled_dot_product_efficient_attention", "aten._scaled_dot_product_math",
    "aten._softmax", "aten.softmax", "aten._log_softmax", "aten.log_softmax",
    "aten.argmax", "aten.multinomial", "aten.native_layer_norm", "aten.layer_norm", "aten.rms_norm",
    "aten.native_group_norm", "aten.silu", "aten.gelu", "aten.embedding", "aten.cross_entropy_loss",
    "aten.nll_loss_forward", "aten.nll_loss_backward", "aten._softmax_backward_data",
    "aten._log_softmax_backward_data", "aten.native_layer_norm_backward",
    "aten.convolution_backward", "aten.embedding_dense_backward",
})
_BLOCKED_ACCELERATOR_DEVICES: frozenset[str] = frozenset({"mps", "cuda"})

_GUARD_LOCK = threading.RLock()
_GUARD_INSTALLED = False
_GUARD_MODE: EagerPyTorchGuardMode | None = None
_NUMPY_GUARD_INSTALLED = False
_NPZ_PATCHED = False
_SESSION_ASSENTED = False
_FRONTEND_LOCAL = threading.local()
_THREAD_GUARD_LOCAL = threading.local()
_MESH_COMPILER_DIR = os.path.dirname(os.path.abspath(__file__))


class EagerPyTorchForbiddenError(RuntimeError):
    """Raised when eager PyTorch native execution is attempted after importing `mesh_compiler`."""


class NumpyTensorNamespaceForbiddenError(RuntimeError):
    """Raised when `numpy` or `.npz` I/O is used in a tensor namespace under `mesh_compiler`."""


def _frontend_depth() -> int:
    return int(getattr(_FRONTEND_LOCAL, "depth", 0))


@contextmanager
def allow_compiler_frontend(reason: str = "compiler_frontend") -> Iterator[None]:
    """Explicit internal scope for AOT compiler-frontend host utilities (weight packing/calibration)."""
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
    cls_name = type(t).__name__
    return "FakeTensor" in cls_name or "Proxy" in cls_name


def _op_base_name(func: Any) -> str:
    parts = (getattr(func, "_name", None) or str(func)).replace("::", ".").split(".")
    return f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else parts[0]


def _format_caller_summary() -> str:
    for frame in reversed(traceback.extract_stack()):
        fn = frame.filename
        if "eager_guard.py" in fn or "/torch/" in fn or "\\torch\\" in fn:
            continue
        return f"{fn}:{frame.lineno} in {frame.name}"
    return "<unknown>"


def request_letter_by_letter_assent(
    warning_text: str, *, phrase: str = ASSENT_PHRASE,
    char_reader: Callable[[], tuple[str, bool]] | None = None, stream: Any = None,
) -> bool:
    """Require interactive letter-by-letter operator assent in raw TTY mode (paste rejected)."""
    out = stream if stream is not None else sys.stderr
    out.write(f"\n{'=' * 78}\n{warning_text}\n{'=' * 78}\n")
    out.flush()
    interactive = char_reader is None
    old_settings: Any = None
    fd = -1
    if interactive:
        if not (sys.stdin.isatty() and out.isatty()):
            return False
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        tty.setraw(fd)
        out.write(f"Type the exact phrase letter-by-letter to allow eager PyTorch execution (paste rejected; Ctrl-C to abort):\r\n  Target: {phrase}\r\n  Input : ")
        out.flush()

        def _tty_read() -> tuple[str, bool]:
            ch_b = os.read(fd, 1)
            if not ch_b:
                return "", False
            burst = bool(select.select([fd], [], [], 0.0)[0])
            while select.select([fd], [], [], 0.0)[0]:
                os.read(fd, 256)
            return ch_b.decode("utf-8", errors="ignore"), burst

        reader: Callable[[], tuple[str, bool]] = _tty_read
    else:
        assert char_reader is not None
        reader = char_reader
    try:
        idx = 0
        while idx < len(phrase):
            ch, has_burst = reader()
            if not ch or ch in ("\x03", "\x04", "\x1b"):
                if interactive:
                    out.write("\r\n[mesh_compiler] Aborted by operator.\r\n"); out.flush()
                return False
            if has_burst:
                idx = 0
                if interactive:
                    out.write("\r\n[mesh_compiler] Paste burst detected and rejected — type ONE letter at a time.\r\n  Input : "); out.flush()
                continue
            if ch == phrase[idx]:
                if interactive:
                    out.write(ch); out.flush()
                idx += 1
            else:
                idx = 0
                if interactive:
                    out.write("\r\n[mesh_compiler] Mismatch — restart from letter 1.\r\n  Input : "); out.flush()
        if interactive:
            out.write("\r\n[mesh_compiler] Interactive letter-by-letter assent recorded for this process.\r\n"); out.flush()
        return True
    finally:
        if interactive and old_settings is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


class EagerPyTorchGuardMode(TorchDispatchMode):
    """Global dispatch mode intercepting eager native PyTorch compute/accelerator ops."""

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        global _SESSION_ASSENTED
        kw = kwargs or {}
        if _SESSION_ASSENTED or _frontend_depth() > 0:
            return func(*args, **kw)
        op_name = _op_base_name(func)
        if op_name.startswith(("mesh.", "vllm_sasser.")):
            return func(*args, **kw)
        tensors = [*_iter_tensors(args), *_iter_tensors(kw)]
        if tensors and all(_is_symbolic_tensor(t) for t in tensors):
            return func(*args, **kw)
        target_dev = kw.get("device")
        td_type = target_dev.type if isinstance(target_dev, torch.device) else (target_dev.split(":")[0].lower() if isinstance(target_dev, str) else "")
        accel = sorted({t.device.type for t in tensors if not _is_symbolic_tensor(t) and t.device.type in _BLOCKED_ACCELERATOR_DEVICES} | ({td_type} if td_type in _BLOCKED_ACCELERATOR_DEVICES else set()))
        if not accel and op_name not in _BLOCKED_COMPUTE_OPS:
            return func(*args, **kw)
        shapes = [f"{tuple(t.shape)}@{t.device.type}:{str(t.dtype).replace('torch.', '')}" for t in tensors[:4]]
        reason = f"accelerator device(s) {accel}" if accel else f"eager compute op `{op_name}` on real tensor(s)"
        warning = (
            f"[mesh_compiler EAGER-PYTORCH INTERLOCK WARNING]\nAttempted to execute native eager PyTorch op `{op_name}` ({reason}).\n"
            f"  Tensors: {shapes}\n  Caller : {_format_caller_summary()}\n"
            "Once `mesh_compiler` is imported, PyTorch is strictly a source DSL for lowering into `libmesh-graph` (`meshlib`)."
        )
        with _GUARD_LOCK:
            if not _SESSION_ASSENTED:
                if not request_letter_by_letter_assent(warning):
                    raise EagerPyTorchForbiddenError(f"{warning}\nBlocked: interactive letter-by-letter assent ('{ASSENT_PHRASE}') was not granted.")
                _SESSION_ASSENTED = True
        return func(*args, **kw)


def _namespace_has(ns: dict[str, Any] | None, *, roots: tuple[str, ...], check_tensor: bool = False) -> bool:
    if not ns:
        return False
    for k, v in ns.items():
        if check_tensor and (k in (*roots, "Tensor") or isinstance(v, torch.Tensor)):
            return True
        if not check_tensor and k in ("numpy", "np") and getattr(v, "__name__", "").split(".")[0] == "numpy":
            return True
        if (mn := getattr(v, "__name__", "")) and isinstance(mn, str) and mn.split(".")[0] in roots:
            return True
        if not check_tensor and (mt := getattr(type(v), "__module__", "")) and isinstance(mt, str) and mt.split(".")[0] in roots:
            return True
    return False


def assert_no_numpy_in_tensor_namespace(ns: dict[str, Any], *, caller: str = "<namespace>") -> None:
    """Fault if both `numpy` and tensors/torch/mesh_compiler coexist in `ns`."""
    if _namespace_has(ns, roots=("numpy",)) and _namespace_has(ns, roots=("torch", "mesh_compiler", "safetensors"), check_tensor=True):
        raise NumpyTensorNamespaceForbiddenError(f"[mesh_compiler NPZ/NUMPY GUARD] Forbidden coexistence of `numpy` and tensors in {caller}.")


def _patch_numpy_npz_faults(np_mod: Any) -> None:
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
                try:
                    cf = str(sys._getframe(1).f_code.co_filename)
                except Exception:
                    cf = ""
                abs_cf = os.path.abspath(cf) if (cf and not cf.startswith("<")) else cf
                if not (_is_exempt_third_party(cf) or abs_cf.startswith(_MESH_COMPILER_DIR + os.sep)):
                    raise NumpyTensorNamespaceForbiddenError(f"[mesh_compiler NPZ/NUMPY GUARD] Forbidden `numpy.{label}(...)` call from {cf or '<unknown>'}.")
                return orig(*args, **kwargs)

            _guarded._mesh_npz_guarded = True  # type: ignore[attr-defined]
            return _guarded

        setattr(np_mod, fn_name, _make_wrapper(orig_fn, fn_name))
    _NPZ_PATCHED = True


def install_numpy_tensor_guard() -> bool:
    """Arm the singular runtime no-numpy & npz faulting guard (idempotent)."""
    global _NUMPY_GUARD_INSTALLED
    install_no_numpy_guard()
    with _GUARD_LOCK:
        if _NUMPY_GUARD_INSTALLED:
            return False
        if "numpy" in sys.modules:
            _patch_numpy_npz_faults(sys.modules["numpy"])
        _NUMPY_GUARD_INSTALLED = True
        return True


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
        _THREAD_GUARD_LOCAL.armed, _THREAD_GUARD_LOCAL.mode = True, mode
        _GUARD_INSTALLED = True
        return True


def ensure_thread_eager_guard() -> bool:
    """Arm `EagerPyTorchGuardMode` on the current thread (TorchDispatchMode is thread-local)."""
    if getattr(_THREAD_GUARD_LOCAL, "armed", False):
        return False
    mode = EagerPyTorchGuardMode()
    mode.__enter__()
    _THREAD_GUARD_LOCAL.armed, _THREAD_GUARD_LOCAL.mode = True, mode
    return True


def eager_guard_status() -> dict[str, Any]:
    return {
        "installed": _GUARD_INSTALLED, "numpy_guard_installed": _NUMPY_GUARD_INSTALLED,
        "session_assented": _SESSION_ASSENTED, "frontend_scope_depth": _frontend_depth(), "assent_phrase": ASSENT_PHRASE,
    }
