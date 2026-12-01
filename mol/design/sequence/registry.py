"""Name -> :class:`SequenceDesigner`, so the choice is config, not an import.

Modelled on the smallest registry that already works in this codebase
(``boltzgen/experimental/rlvr/.../refold/__init__.py``): a dict and a lookup.
No plugin discovery, no entry points. Swapping ProteinMPNN for something else
should be a string in a config file and one new module, nothing more.

Construction is lazy -- ``register`` takes a factory, not an instance -- so
importing this module never loads a model or touches a GPU. A designer that
cannot be imported in the current environment (ProteinMPNN and Mol-1 have
incompatible torch pins) fails when you ask for it, with a message naming the
missing piece, rather than at import time for everyone.
"""

from __future__ import annotations

from typing import Callable, Mapping

from .base import SequenceDesigner

_REGISTRY: dict[str, Callable[..., SequenceDesigner]] = {}


def register(name: str, factory: Callable[..., SequenceDesigner]) -> None:
    """Make ``name`` available to :func:`build`."""
    if name in _REGISTRY:
        raise ValueError(f"sequence designer {name!r} is already registered")
    _REGISTRY[name] = factory


def available() -> tuple[str, ...]:
    """Registered names, for error messages and ``--help``."""
    return tuple(sorted(_REGISTRY))


def build(name: str, **kwargs) -> SequenceDesigner:
    """Construct the designer called ``name``.

    ``kwargs`` go to that designer's own constructor -- weights path, device,
    temperature. Deliberately untyped here: the whole point of the seam is
    that this module knows nothing about any particular model's options.
    """
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown sequence designer {name!r}; registered: "
            f"{', '.join(available()) or '<none>'}"
        ) from None
    return factory(**kwargs)


def register_builtins() -> None:
    """Register the designers that ship with this repo.

    Imports are inside the function and failures are swallowed per designer:
    one unavailable backend must not make the registry unusable for the
    others. :func:`build` still raises a clear error if you ask for one that
    did not load.
    """
    try:
        from .proteinmpnn import ProteinMPNNDesigner
        register(ProteinMPNNDesigner.name, ProteinMPNNDesigner)
    except ImportError:
        pass
    try:
        from .identity import NativeSequenceDesigner
        register(NativeSequenceDesigner.name, NativeSequenceDesigner)
    except ImportError:
        pass
