"""Lets SAM Audio import on macOS, where two of its dependencies can fail to.

- xformers <0.0.36 can't be built with Apple's clang, and 0.0.36 lacks
  AttentionBias. SAM Audio's dependency perception-models imports that and
  fmha but only uses them for attention types SAM Audio doesn't select.
- torchcodec needs FFmpeg's shared libraries. SAM Audio only uses it to read
  audio/video files, and aim-sep always passes tensors.
"""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from types import ModuleType

# package -> {submodule: names that SAM Audio imports from it}
_OPTIONAL = {
    "xformers": {"xformers.ops": ["AttentionBias", "fmha"]},
    "torchcodec": {
        "torchcodec.decoders": ["AudioDecoder", "VideoDecoder"],
        "torchcodec.encoders": ["AudioEncoder"],
    },
}


def _placeholder(package: str, name: str) -> type:
    def fail(*args, **kwargs):
        raise RuntimeError(f"{package}'s {name} is not available in this environment")

    # fmha is a module, so calls look like fmha.memory_efficient_attention(...)
    return type(name, (), {"__init__": fail, "memory_efficient_attention": staticmethod(fail)})


def _module(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, None, is_package=True)
    module.__path__ = []
    return module


def _loaded(package: str) -> dict[str, ModuleType]:
    return {name: module for name, module in sys.modules.items()
            if name == package or name.startswith(package + ".")}


def _restore(package: str, modules: dict[str, ModuleType]) -> None:
    for name in _loaded(package):
        del sys.modules[name]
    sys.modules.update(modules)


@contextmanager
def sam_audio_imports():
    """While active on macOS, packages in _OPTIONAL that can't be imported, or
    lack a needed name, are replaced by placeholders that raise if used. On exit,
    modules that were already imported are put back. Does nothing elsewhere."""
    replaced = {}  # package -> its modules that were imported before
    try:
        if sys.platform == "darwin":
            for package, submodules in _OPTIONAL.items():
                before = _loaded(package)
                try:
                    for name, attrs in submodules.items():
                        module = importlib.import_module(name)
                        for attr in attrs:
                            getattr(module, attr)
                    continue
                except (ImportError, AttributeError, OSError, RuntimeError):
                    replaced[package] = before
                    _restore(package, {})  # also drops what a failed import left behind
                sys.modules[package] = parent = _module(package)
                for name, attrs in submodules.items():
                    sys.modules[name] = child = _module(name)
                    setattr(parent, name.rpartition(".")[2], child)
                    for attr in attrs:
                        setattr(child, attr, _placeholder(package, attr))
        yield
    finally:
        for package, before in replaced.items():
            _restore(package, before)
