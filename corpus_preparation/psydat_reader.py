#!/usr/bin/env python3
"""Dependency-free reader for PsychoPy .psydat files.

A .psydat is a pickled psychopy.data.ExperimentHandler. PsychoPy is NOT installed
in this environment (and would be a heavy dependency), so we unpickle with a
permissive Unpickler that substitutes a generic dict-subclass stub for every
psychopy/unknown class while letting numpy + builtins resolve normally. The trial
rows (psychopy.data.trial.TrialType) are dict subclasses, so the stub subclasses
dict to support the SETITEM opcodes pickle emits for them.

This recovers exactly the data the "*_formatted.xlsx" files were built from:
the ExperimentHandler's `entries` list (one dict per logged routine, incl. the
per-component `.started`/`.stopped` onsets) and `extraInfo` (incl. expStart).

Security note: pickle can execute arbitrary code on load. These .psydat files are
the study's own first-party recordings from the local T7 drive (trusted). This
reader is additionally hardened: find_class resolves ONLY numpy + a small set of
stdlib modules to real classes and substitutes an inert dict-subclass stub for
everything else, so no third-party __reduce__/__setstate__ callables are invoked.
"""

from __future__ import annotations

import pickle
from pathlib import Path


class _Stub(dict):
    """Generic stand-in for any psychopy/unknown pickled class.

    Subclasses dict so dict-subclass instances (e.g. TrialType) accept the
    SETITEMS opcode; __setstate__ captures instance attributes.
    """

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_state"] = state


_STUB_CACHE: dict[str, type] = {}


def _make_stub(qualname: str) -> type:
    if qualname not in _STUB_CACHE:
        _STUB_CACHE[qualname] = type(
            qualname.replace(".", "_"), (_Stub,), {"_qualname": qualname}
        )
    return _STUB_CACHE[qualname]


_REAL_MODULES = ("numpy",)
_REAL_EXACT = {"builtins", "copyreg", "_codecs"}


class _PermissiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (
            module.startswith(_REAL_MODULES)
            or module in _REAL_EXACT
            or module.startswith("collections")
        ):
            try:
                return super().find_class(module, name)
            except Exception:
                pass
        return _make_stub(f"{module}.{name}")


def load_psydat(path: str | Path):
    """Return the (stub) ExperimentHandler restored from a .psydat file."""
    with open(path, "rb") as f:
        return _PermissiveUnpickler(f).load()


def get_entries(handler) -> list:
    """The list of logged routine rows (dicts)."""
    d = getattr(handler, "__dict__", {})
    return d.get("entries") or d.get("_entries") or []


def get_extra_info(handler) -> dict:
    d = getattr(handler, "__dict__", {})
    ei = d.get("extraInfo") or {}
    return dict(ei) if hasattr(ei, "keys") else {}
