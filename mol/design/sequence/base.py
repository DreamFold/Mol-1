"""Stage 2 of design: read a sequence off a backbone.

Stage 1 (Mol-1 diffusion) produces backbone coordinates for the designed
positions but says nothing about which amino acids they are -- by
construction, since the designed residue carries no identity. Stage 2 answers
that: given the coordinates, which sequence would fold into this shape?

THIS FILE IS THE SEAM, AND IT IS DELIBERATELY NARROW.
-----------------------------------------------------
ProteinMPNN is one answer. It will not be the only one -- an antibody-aware
model, an ESM-family model, or Mol-1's own sequence head could each replace
it. So the contract here is expressed in the two things every such model
agrees on and nothing else:

    in   backbone coordinates + which positions are free to change
    out  one amino acid per designed position, with a score

No file paths, no model weights, no temperature, no tokenizer, no torch
device. Those are an implementation's own business and belong in its
constructor. A caller that has to know which designer it is holding means the
seam has leaked, and the next model will not fit through it.

What a replacement must NOT have to do:
  * know anything about Mol-1's featurizer, tokens, or residue tables;
  * run on the same GPU, in the same process, or even in the same image --
    ProteinMPNN and Mol-1 have incompatible torch pins today;
  * preserve the framework. :attr:`BackboneDesign.design_mask` says which
    positions are free; everything else is context to condition on, and
    returning a different residue there is an error, not a suggestion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class BackboneDesign:
    """One structure handed to a sequence designer.

    Attributes
    ----------
    coords:
        ``(N_res, n_atoms, 3)`` float array. Atom order is
        :data:`mol.design.residue.DESIGN_ATOMS` -- ``N CA C O CB``. Framework
        residues are included at the same five atoms, so the array is
        rectangular and a designer never has to reason about ragged input.
    chain_id:
        ``(N_res,)`` of strings. Chain breaks matter to every inverse-folding
        model; passing one flat sequence of residues silently asks it to
        design a peptide bond across an interface.
    design_mask:
        ``(N_res,)`` bool. True where the designer may choose. False positions
        are context and must come back unchanged.
    native_sequence:
        Optional ``(N_res,)`` of three-letter codes. Known for the framework;
        used to pin fixed positions and, when a ground truth exists, to score
        recovery. ``None`` on a genuine design task.
    residue_index:
        Optional ``(N_res,)`` author numbering, carried through so results can
        be written back to the structure they came from.
    """

    coords: np.ndarray
    chain_id: np.ndarray
    design_mask: np.ndarray
    native_sequence: Optional[np.ndarray] = None
    residue_index: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        n = len(self.coords)
        for name in ("chain_id", "design_mask"):
            got = len(getattr(self, name))
            if got != n:
                raise ValueError(
                    f"{name} has {got} entries but coords has {n} residues")
        for name in ("native_sequence", "residue_index"):
            value = getattr(self, name)
            if value is not None and len(value) != n:
                raise ValueError(
                    f"{name} has {len(value)} entries but coords has {n}")
        if self.coords.ndim != 3 or self.coords.shape[-1] != 3:
            raise ValueError(
                f"coords must be (N_res, n_atoms, 3), got {self.coords.shape}")
        if not bool(np.asarray(self.design_mask).any()):
            raise ValueError("design_mask selects no positions")

    @property
    def n_designed(self) -> int:
        return int(np.asarray(self.design_mask).sum())


@dataclass(frozen=True)
class SequenceResult:
    """What a designer returns for one :class:`BackboneDesign`.

    ``sequence`` covers every residue, not only the designed ones, so the
    result can be written straight back to a structure. Fixed positions carry
    their input residue; :meth:`validate` enforces that rather than trusting
    it.
    """

    sequence: np.ndarray              # (N_res,) three-letter codes
    score: float                      # designer-defined; lower is better
    per_residue_score: Optional[np.ndarray] = None   # (N_res,)
    metadata: dict = field(default_factory=dict)

    def validate(self, request: BackboneDesign) -> None:
        """Check a designer honoured the contract. Call it on every result.

        Silent framework mutation is the failure mode worth catching here: a
        designer that quietly rewrites a fixed position produces a structure
        that still looks plausible and is no longer the molecule asked for.
        """
        if len(self.sequence) != len(request.coords):
            raise ValueError(
                f"designer returned {len(self.sequence)} residues for a "
                f"{len(request.coords)}-residue backbone")
        if request.native_sequence is not None:
            fixed = ~np.asarray(request.design_mask, dtype=bool)
            changed = fixed & (
                np.asarray(self.sequence) != np.asarray(request.native_sequence))
            if changed.any():
                where = np.flatnonzero(changed)[:5].tolist()
                raise ValueError(
                    f"designer changed {int(changed.sum())} fixed position(s), "
                    f"e.g. index {where}. Fixed positions are context, not "
                    f"suggestions.")

    def designed_sequence(self, request: BackboneDesign) -> np.ndarray:
        """Just the designed positions, in order."""
        return np.asarray(self.sequence)[np.asarray(request.design_mask, bool)]


@runtime_checkable
class SequenceDesigner(Protocol):
    """Anything that can turn a backbone into a sequence.

    A ``Protocol`` rather than a base class on purpose: an implementation can
    be a thin wrapper over a subprocess, an HTTP call to a service, or a Ray
    actor holding a model, and none of those want to inherit from us.
    """

    #: Short stable name used by the registry and written into results, so a
    #: finished design records which model chose its sequence.
    name: str

    def design(self, request: BackboneDesign, *,
               num_sequences: int = 1) -> Sequence[SequenceResult]:
        """Propose ``num_sequences`` sequences, best first.

        Must be deterministic given the same request and the same seed state,
        or A/B comparisons between designers mean nothing.
        """
        ...
