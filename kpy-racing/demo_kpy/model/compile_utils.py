"""Background ``torch.compile`` with a persistent, environment-keyed cache.

Design goals:

* **Eager first, compiled later.**  Each selectable model is wrapped in a
  daemon thread that deep-copies the eager module, runs ``torch.compile`` on
  the copy and executes one dummy forward (that is where Inductor actually
  compiles).  Requests keep using the eager module installed at startup; the
  moment compilation finishes the setter callback swaps the compiled copy in
  so all later inference uses it.  A failed compile only prints a warning and
  leaves the eager module in place.
* **Cache survives restarts, but not environment changes.**  Inductor's disk
  cache lives under ``<demo_kpy>/.torch_compile_cache/inductor``.  A small
  ``environment.json`` records the PyTorch / CUDA / Python / platform
  fingerprint; if the current process differs from the recorded one the cached
  artefacts are deleted so the graphs are rebuilt instead of reused.
* **Clearable.**  :func:`clear_cache` and ``CompileManager.clear_cache`` remove
  all cached artefacts and print a notice that the next compile will start from
  scratch.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import threading
import time
import types
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_ROOT = PACKAGE_ROOT / ".torch_compile_cache"
ENV_FILE_NAME = "environment.json"
COMPILE_BACKEND = "inductor"
# Never traverse into modules (e.g. an adapter holding a reference to ``torch``),
# classes or callables: only containers and plain instances can own a model.
_SKIP_TYPES = (
    str, bytes, int, float, bool, type(None),
    types.ModuleType, type,
    types.FunctionType, types.BuiltinFunctionType, types.MethodType,
)


def torch_compile_supported() -> bool:
    """Return True when the installed PyTorch exposes ``torch.compile``.

    Returns:
        bool.

    Example:
        if torch_compile_supported():
            ...
    """
    return hasattr(torch, "compile")


def environment_info() -> dict:
    """Describe the toolchain that determines compiled-graph validity.

    Returns:
        Dict with PyTorch version, CUDA version, Python version, platform and
        backend name.

    Example:
        environment_info()["torch"]   # '2.15.0+cpu'
    """
    return {
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cuda_available": bool(torch.cuda.is_available()),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "backend": COMPILE_BACKEND,
    }


def _remove_directory_contents(root: Path) -> int:
    """Delete everything under ``root`` except the directory itself.

    Parameters:
        root: Existing cache directory.

    Returns:
        Number of removed files/directories.

    Example:
        removed = _remove_directory_contents(Path('/tmp/cache'))
    """
    removed = 0
    if not root.is_dir():
        return 0
    for child in root.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
            removed += 1
        except OSError:
            continue
    return removed


def clear_cache(cache_root=None, quiet: bool = False) -> dict:
    """Delete the compiled-graph cache and warn that recompilation is needed.

    Parameters:
        cache_root: Cache directory; defaults to ``DEFAULT_CACHE_ROOT``.
        quiet: True suppresses the printed notice.

    Returns:
        Dict with ``ok``, ``cache_dir``, ``removed`` and ``message``.

    Example:
        clear_cache()
    """
    root = Path(cache_root or DEFAULT_CACHE_ROOT)
    removed = _remove_directory_contents(root)
    message = (
        f"已清空 torch.compile 缓存（{root}）。"
        "下次启动/下次编译将重新编译所有模型，首次编译耗时较长；"
        "编译完成前会自动继续使用未编译模型。"
    )
    if not quiet:
        print(f"[compile] {message}", flush=True)
    return {
        "ok": True,
        "cache_dir": str(root),
        "removed": int(removed),
        "message": message,
    }


def prepare_cache(cache_root=None) -> dict:
    """Prepare the cache directory and invalidate it on environment change.

    Parameters:
        cache_root: Cache directory; defaults to ``DEFAULT_CACHE_ROOT``.

    Returns:
        Dict with ``root``, ``environment``, ``previous`` and
        ``recompiled_needed``.

    Example:
        info = prepare_cache()
        info["recompiled_needed"]   # True on first run / after env change
    """
    root = Path(cache_root or DEFAULT_CACHE_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    env = environment_info()
    record_path = root / ENV_FILE_NAME
    previous = None
    if record_path.is_file():
        try:
            previous = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None

    changed = previous != env
    if changed:
        if previous is not None:
            diff_keys = [k for k in set(env) | set(previous)
                         if env.get(k) != previous.get(k)]
            print(
                "[compile] 检测到环境变化（"
                + ", ".join(f"{k}: {previous.get(k)} -> {env.get(k)}" for k in diff_keys)
                + "），清空旧编译缓存并重新编译。",
                flush=True,
            )
        else:
            print(
                "[compile] 编译缓存不存在或已清空，将重新编译所有模型"
                "（编译完成前继续使用未编译模型）。",
                flush=True,
            )
        _remove_directory_contents(root)
        record_path.write_text(
            json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    inductor_dir = root / "inductor"
    inductor_dir.mkdir(parents=True, exist_ok=True)
    # Inductor reads this environment variable when its cache object is created,
    # so set it before any torch.compile call.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    try:  # newer PyTorch also exposes the setting on the config object
        import torch._inductor.config as inductor_config

        if hasattr(inductor_config, "cache_dir"):
            inductor_config.cache_dir = str(inductor_dir)
    except Exception:
        pass
    return {
        "root": str(root),
        "environment": env,
        "previous": previous,
        "recompiled_needed": bool(changed),
    }


def is_compiled(module) -> bool:
    """Return True when ``module`` is already a ``torch.compile`` wrapper.

    Parameters:
        module: Any object (typically ``torch.nn.Module``).

    Returns:
        bool.

    Example:
        if not is_compiled(model):
            ...
    """
    if getattr(module, "_orig_mod", None) is not None:
        return True
    cls = type(module)
    if cls.__name__ == "OptimizedModule" and cls.__module__.startswith("torch._dynamo"):
        return True
    return getattr(module, "_torchdynamo_orig_callable", None) is not None


def find_module_slots(root_obj, max_depth: int = 5):
    """Locate every unique ``torch.nn.Module`` reachable from ``root_obj``.

    Walks plain object attributes, dicts, lists and tuples (not inside a module
    once it is reached) to find both the module and every place that references
    it, so a compiled replacement can be installed everywhere.

    Parameters:
        root_obj: Adapter / engine object to scan.
        max_depth: Maximum nesting depth to traverse.

    Returns:
        List of ``(module, [(owner, key), ...])`` pairs, one per unique module.

    Example:
        slots = find_module_slots(adapter)
        module, refs = slots[0]
    """
    order: list[int] = []
    refs: dict[int, list[tuple[object, object]]] = {}
    modules: dict[int, object] = {}
    seen: set[int] = set()

    def walk(obj, owner, key, depth):
        if isinstance(obj, _SKIP_TYPES):
            return
        ident = id(obj)
        if ident in seen:
            return
        seen.add(ident)
        if isinstance(obj, torch.nn.Module):
            if ident not in modules:
                modules[ident] = obj
                order.append(ident)
                refs[ident] = []
            if owner is not None:
                refs[ident].append((owner, key))
            return
        if depth <= 0:
            return
        if isinstance(obj, dict):
            for k, v in list(obj.items()):
                walk(v, obj, k, depth - 1)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(list(obj)):
                walk(v, obj, i, depth - 1)
        elif hasattr(obj, "__dict__"):
            for k, v in list(vars(obj).items()):
                if k.startswith("__"):
                    continue
                walk(v, obj, k, depth - 1)

    walk(root_obj, None, None, max_depth)
    return [(modules[i], refs[i]) for i in order]


def assign_slot(owner, key, value) -> None:
    """Write ``value`` into one owner/key reference found by ``find_module_slots``.

    Parameters:
        owner: Object, dict or list holding the reference.
        key: Attribute name or mapping/index key.
        value: Replacement object.

    Returns:
        None.

    Example:
        assign_slot(engine, 'model', compiled)
    """
    if isinstance(owner, (dict, list)):
        try:
            owner[key] = value
            return
        except TypeError:
            pass
    try:
        setattr(owner, key, value)
    except Exception:
        pass


class CompileManager:
    """Submit models for background compilation and track per-model state.

    States: ``eager`` (not submitted / disabled), ``compiling``, ``compiled``,
    ``failed`` (eager stays active), ``skipped`` (no warmup spec or non-torch).
    """

    def __init__(self, cache_root=None, enabled: bool = True):
        """Create the manager and prepare the disk cache.

        Parameters:
            cache_root: Cache directory; defaults to ``DEFAULT_CACHE_ROOT``.
            enabled: False disables all compilation (models stay eager).

        Example:
            manager = CompileManager(enabled=True)
        """
        self.cache_root = Path(cache_root or DEFAULT_CACHE_ROOT)
        self.enabled = bool(enabled) and torch_compile_supported()
        self._lock = threading.RLock()
        self._states: dict[str, dict] = {}
        self._threads: dict[str, threading.Thread] = {}
        self.cache_info: dict = {}
        if not torch_compile_supported():
            print("[compile] 当前 PyTorch 不支持 torch.compile，全部模型使用未编译版本。", flush=True)
        elif not enabled:
            print("[compile] 已通过参数关闭 torch.compile，全部模型使用未编译版本。", flush=True)
        else:
            self.cache_info = prepare_cache(self.cache_root)

    # ------------------------------------------------------------------ #
    def set_state(self, name: str, state: str, **detail) -> None:
        """Record a status entry for one model.

        Parameters:
            name: Model id / display name.
            state: One of eager/compiling/compiled/failed/skipped.
            detail: Extra JSON-friendly fields (``detail``, ``elapsed_sec``).

        Returns:
            None.

        Example:
            manager.set_state("kpy", "compiling")
        """
        with self._lock:
            entry = {"state": state, "updated_at": round(time.time(), 3)}
            entry.update(detail)
            self._states[name] = entry

    def submit(self, name: str, module, swap, warmup, skip_reason=None) -> dict:
        """Start compiling ``module`` in the background.

        The caller keeps using its eager module; ``swap(compiled)`` is called
        from the worker thread once the compiled copy has been warmed up.

        Parameters:
            name: Model id used in status output.
            module: Eager ``torch.nn.Module`` currently in use.
            swap: Callable receiving the compiled module; must install it into
                every place that currently holds ``module``.
            warmup: Callable receiving the compiled module; performs one dummy
                forward so Inductor finishes compiling inside the worker.
            skip_reason: When set, only records a ``skipped`` state.

        Returns:
            The current state dict of this submission.

        Example:
            manager.submit("kpy", model, _install, warmup_kpy)
        """
        if skip_reason is not None:
            self.set_state(name, "skipped", detail=str(skip_reason))
            return self.status()["models"][name]
        if not self.enabled:
            self.set_state(name, "eager", detail="disabled")
            return self.status()["models"][name]
        with self._lock:
            existing = self._states.get(name)
            if existing and existing.get("state") in ("compiling", "compiled"):
                return existing
        if is_compiled(module):
            self.set_state(name, "compiled", detail="already compiled")
            return self.status()["models"][name]
        self.set_state(name, "compiling")
        thread = threading.Thread(
            target=self._run,
            args=(name, module, swap, warmup),
            daemon=True,
            name=f"compile-{name}",
        )
        with self._lock:
            self._threads[name] = thread
        thread.start()
        return self.status()["models"][name]

    def _run(self, name, module, swap, warmup) -> None:
        """Worker: deep-copy, compile, warm up, then swap into service."""
        started = time.time()
        try:
            eager_copy = copy.deepcopy(module)
            eager_copy.eval()
            compiled = torch.compile(eager_copy, backend=COMPILE_BACKEND)
            with torch.inference_mode():
                warmup(compiled)
            swap(compiled)
            elapsed = time.time() - started
            self.set_state(name, "compiled", detail="ok", elapsed_sec=round(elapsed, 2))
            print(
                f"[compile] {name} 编译完成（{elapsed:.1f}s），后续推理已切换到编译版。",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - any failure must fall back
            elapsed = time.time() - started
            self.set_state(
                name, "failed", detail=f"{type(exc).__name__}: {exc}",
                elapsed_sec=round(elapsed, 2),
            )
            print(
                f"[compile] {name} 编译失败（{type(exc).__name__}: {exc}），"
                "继续使用未编译模型。",
                flush=True,
            )

    def wait(self, name: str, timeout: float | None = None) -> str:
        """Block until the worker of ``name`` finishes (used by tests).

        Parameters:
            name: Model id passed to ``submit``.
            timeout: Seconds to wait, or None for no limit.

        Returns:
            Final state string (e.g. ``'compiled'`` / ``'failed'``).

        Example:
            manager.wait('kpy', timeout=30)
        """
        thread = self._threads.get(name)
        if thread is not None:
            thread.join(timeout)
        return self.status()["models"].get(name, {}).get("state", "unknown")

    def wait_all(self, timeout: float | None = None) -> None:
        """Block until every submitted worker finishes.

        Parameters:
            timeout: Total timeout in seconds or None.

        Returns:
            None.

        Example:
            manager.wait_all(timeout=120)
        """
        deadline = None if timeout is None else time.time() + timeout
        for thread in list(self._threads.values()):
            remaining = None if deadline is None else max(0.0, deadline - time.time())
            thread.join(remaining)

    def clear_cache(self) -> dict:
        """Clear the on-disk compiled cache and warn about recompilation.

        Returns:
            Result dict from :func:`clear_cache`.

        Example:
            manager.clear_cache()["message"]
        """
        result = clear_cache(self.cache_root)
        self.cache_info["cleared"] = True
        return result

    def status(self) -> dict:
        """Snapshot of all model compile states plus cache metadata.

        Returns:
            JSON-ready dict ``{enabled, cache_dir, cache, models}``.

        Example:
            manager.status()["models"]["kpy"]["state"]
        """
        with self._lock:
            models = copy.deepcopy(self._states)
        cache = dict(self.cache_info)
        cache["cache_dir"] = str(self.cache_root)
        return {
            "enabled": bool(self.enabled),
            "backend": COMPILE_BACKEND,
            "models": models,
            "cache": cache,
        }
